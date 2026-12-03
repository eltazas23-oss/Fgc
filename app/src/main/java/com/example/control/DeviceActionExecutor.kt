package com.example.control

import android.content.Context
import android.media.AudioManager
import android.os.Build
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.view.KeyEvent
import com.example.model.AppProfile
import com.example.model.DetectionSource
import com.example.model.DeviceAction
import com.example.model.GestureEvent
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.model.PointerMode
import com.example.service.GestureControlAccessibilityService
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.roundToInt
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow

object DeviceActionExecutor {
  private val eventIdCounter = AtomicLong(1L)

  private val _events = MutableSharedFlow<GestureEvent>(extraBufferCapacity = 32)
  val events: SharedFlow<GestureEvent> = _events.asSharedFlow()

  private val _inAppBrightness = MutableStateFlow<Float?>(null)
  val inAppBrightness: StateFlow<Float?> = _inAppBrightness.asStateFlow()

  private val _analogVolumeLive = MutableStateFlow<Int?>(null)
  val analogVolumeLive: StateFlow<Int?> = _analogVolumeLive.asStateFlow()

  private const val BRIGHTNESS_PREFS_NAME = "gestocam_brightness_backup"
  private const val KEY_SAVED_BRIGHTNESS_MODE = "saved_brightness_mode"
  private const val KEY_SAVED_BRIGHTNESS_BYTE = "saved_brightness_byte"

  private val stateLock = Any()
  private val brightnessWriteLock = Any()
  private var brightnessSessionEpoch: Long = 0L
  private var lastAppliedVolumeStep = -1
  private var lastAppliedBrightnessByte = -1
  private var savedSystemBrightnessMode: Int? = null
  private var savedSystemBrightnessByte: Int? = null
  private var hasAttemptedBrightnessBaseline = false

  fun setDragCancelledHandler(handler: (() -> Unit)?) {
    GestureControlAccessibilityService.onDragCancelledListener = handler
  }

  fun restorePersistedBrightnessIfNeeded(context: Context) {
    if (_inAppBrightness.value != null) return
    val prefs = context.applicationContext.getSharedPreferences(BRIGHTNESS_PREFS_NAME, Context.MODE_PRIVATE)
    if (
      !prefs.contains(KEY_SAVED_BRIGHTNESS_MODE) &&
        !prefs.contains(KEY_SAVED_BRIGHTNESS_BYTE)
    ) {
      return
    }
    clearInAppBrightness(context)
  }

  fun clearInAppBrightness(context: Context? = null) {
    val modeToRestore: Int?
    val brightnessToRestore: Int?
    val prefs =
      context?.applicationContext?.getSharedPreferences(BRIGHTNESS_PREFS_NAME, Context.MODE_PRIVATE)
    synchronized(stateLock) {
      brightnessSessionEpoch++
      lastAppliedBrightnessByte = -1
      lastAppliedVolumeStep = -1
      modeToRestore =
        savedSystemBrightnessMode
          ?: prefs
            ?.takeIf { it.contains(KEY_SAVED_BRIGHTNESS_MODE) }
            ?.getInt(KEY_SAVED_BRIGHTNESS_MODE, -1)
            ?.takeIf { it >= 0 }
      brightnessToRestore =
        savedSystemBrightnessByte
          ?: prefs
            ?.takeIf { it.contains(KEY_SAVED_BRIGHTNESS_BYTE) }
            ?.getInt(KEY_SAVED_BRIGHTNESS_BYTE, -1)
            ?.takeIf { it in 0..255 }
      savedSystemBrightnessMode = null
      savedSystemBrightnessByte = null
      hasAttemptedBrightnessBaseline = false
    }
    synchronized(brightnessWriteLock) {
      prefs?.edit()?.remove(KEY_SAVED_BRIGHTNESS_MODE)?.remove(KEY_SAVED_BRIGHTNESS_BYTE)?.apply()
      _inAppBrightness.value = null
      if (context != null && Settings.System.canWrite(context)) {
        runCatching {
          brightnessToRestore?.let { prevVal ->
            Settings.System.putInt(
              context.contentResolver,
              Settings.System.SCREEN_BRIGHTNESS,
              prevVal.coerceIn(0, 255),
            )
          }
          modeToRestore?.let { prevMode ->
            Settings.System.putInt(
              context.contentResolver,
              Settings.System.SCREEN_BRIGHTNESS_MODE,
              prevMode,
            )
          }
        }
      }
    }
  }

  fun execute(
    context: Context,
    gesture: GestureType?,
    gestureLabel: String = gesture?.displayName ?: "Gesto",
    action: DeviceAction,
    source: DetectionSource,
    confidence: Float,
    hapticEnabled: Boolean,
    activeProfile: AppProfile = AppProfile.GENERAL,
  ): GestureEvent {
    if (hapticEnabled) {
      triggerHaptic(context)
    }

    val (executedGlobally, statusMsg) =
      when (action) {
        DeviceAction.NONE -> false to "Sin acción asignada"
        DeviceAction.MEDIA_PLAY_PAUSE -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE)
          ok to if (ok) "Multimedia: Play / Pausa" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.MEDIA_NEXT -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_NEXT)
          ok to if (ok) "Multimedia: Siguiente pista" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.MEDIA_PREVIOUS -> {
          val ok = dispatchMediaKey(context, KeyEvent.KEYCODE_MEDIA_PREVIOUS)
          ok to if (ok) "Multimedia: Pista anterior" else "No se pudo enviar evento multimedia"
        }
        DeviceAction.VOLUME_UP -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_RAISE)
          ok to if (ok) "Volumen +1" else "No se pudo ajustar el volumen del sistema"
        }
        DeviceAction.VOLUME_DOWN -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_LOWER)
          ok to if (ok) "Volumen -1" else "No se pudo ajustar el volumen del sistema"
        }
        DeviceAction.VOLUME_MUTE -> {
          val ok = adjustVolume(context, AudioManager.ADJUST_TOGGLE_MUTE)
          ok to if (ok) "Audio silenciado / restaurado" else "No se pudo silenciar el volumen"
        }
        DeviceAction.TOGGLE_DETECTOR_PAUSE -> {
          true to "Estado de pausa alternado"
        }
        else -> {
          val service = GestureControlAccessibilityService.instance
          if (service != null) {
            val ok = service.executeAction(action)
            if (ok) {
              true to "Ejecutado globalmente: ${action.displayName}"
            } else {
              val unsupportedApi =
                Build.VERSION.SDK_INT < Build.VERSION_CODES.P &&
                  (action == DeviceAction.GLOBAL_LOCK_SCREEN ||
                    action == DeviceAction.GLOBAL_SCREENSHOT)
              false to
                if (unsupportedApi) "No soportado por la versión del sistema"
                else "Acción rechazada por el sistema o pantalla bloqueada"
            }
          } else {
            false to "Modo prueba en app (activa Accesibilidad para control global)"
          }
        }
      }

    val event =
      GestureEvent(
        id = eventIdCounter.getAndIncrement(),
        gestureLabel = gestureLabel,
        gestureType = gesture,
        action = action,
        source = source,
        confidence = confidence,
        timestampMs = System.currentTimeMillis(),
        executedGlobally = executedGlobally,
        statusMessage = statusMsg,
        activeProfile = activeProfile,
      )
    _events.tryEmit(event)
    return event
  }

  fun executePointerTap(
    context: Context,
    normalizedX: Float,
    normalizedY: Float,
    pointerMode: PointerMode,
    hapticEnabled: Boolean,
    activeProfile: AppProfile,
  ) {
    if (hapticEnabled) triggerHaptic(context)
    val service = GestureControlAccessibilityService.instance
    val ok = service?.dispatchTapAt(normalizedX, normalizedY) == true
    val xPct = (normalizedX * 100).roundToInt()
    val yPct = (normalizedY * 100).roundToInt()
    _events.tryEmit(
      GestureEvent(
        id = eventIdCounter.getAndIncrement(),
        gestureLabel = "${pointerMode.shortLabel} ($xPct%, $yPct%)",
        gestureType = null,
        action = DeviceAction.TOUCH_CENTER_TAP,
        source =
          if (pointerMode == PointerMode.HEAD_POINTER) DetectionSource.FACE_HEAD
          else DetectionSource.POSE_HAND,
        confidence = 0.94f,
        timestampMs = System.currentTimeMillis(),
        executedGlobally = ok,
        statusMessage =
          if (ok) "Toque aéreo en ($xPct%, $yPct%)"
          else "Cursor en ($xPct%, $yPct%) • Activa Accesibilidad para tap global",
        activeProfile = activeProfile,
      )
    )
  }

  fun updateSystemPointerOverlay(
    pos: NormalizedPoint?,
    pointerMode: PointerMode,
    isPinching: Boolean,
    isDragging: Boolean,
  ) {
    GestureControlAccessibilityService.instance?.updateFloatingPointer(
      normalizedX = pos?.x,
      normalizedY = pos?.y,
      pointerMode = pointerMode,
      isPinching = isPinching,
      isDragging = isDragging,
    )
  }

  fun startPointerDrag(
    context: Context,
    pos: NormalizedPoint,
    pointerMode: PointerMode,
    hapticEnabled: Boolean,
    activeProfile: AppProfile,
  ) {
    if (hapticEnabled) triggerHaptic(context)
    val service = GestureControlAccessibilityService.instance
    val canDrag = service != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O
    if (service != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
      service.startPointerDrag(pos.x, pos.y)
    }
    val xPct = (pos.x * 100).roundToInt()
    val yPct = (pos.y * 100).roundToInt()
    val statusMsg =
      when {
        service == null -> "Cursor en ($xPct%, $yPct%) • Activa Accesibilidad para arrastre global"
        Build.VERSION.SDK_INT < Build.VERSION_CODES.O -> "Arrastre continuo requiere Android 8.0+"
        else -> "Arrastre aéreo iniciado"
      }
    _events.tryEmit(
      GestureEvent(
        id = eventIdCounter.getAndIncrement(),
        gestureLabel = "${pointerMode.shortLabel} Arrastre ($xPct%, $yPct%)",
        gestureType = null,
        action = DeviceAction.TOUCH_SCROLL_DOWN,
        source = DetectionSource.MEDIAPIPE_21,
        confidence = 0.94f,
        timestampMs = System.currentTimeMillis(),
        executedGlobally = canDrag,
        statusMessage = statusMsg,
        activeProfile = activeProfile,
        countsTowardSandboxNav = false,
      )
    )
  }

  fun movePointerDrag(pos: NormalizedPoint) {
    GestureControlAccessibilityService.instance?.movePointerDrag(pos.x, pos.y)
  }

  fun endPointerDrag(pos: NormalizedPoint) {
    GestureControlAccessibilityService.instance?.endPointerDrag(pos.x, pos.y)
  }

  fun applyContinuousVolume(context: Context, level01: Float) {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
    val maxVol = audioManager.getStreamMaxVolume(AudioManager.STREAM_MUSIC).coerceAtLeast(1)
    val targetStep = (level01.coerceIn(0f, 1f) * maxVol).roundToInt().coerceIn(0, maxVol)
    val shouldApply =
      synchronized(stateLock) {
        if (targetStep != lastAppliedVolumeStep) {
          lastAppliedVolumeStep = targetStep
          true
        } else {
          false
        }
      }
    if (shouldApply) {
      runCatching {
        audioManager.setStreamVolume(AudioManager.STREAM_MUSIC, targetStep, AudioManager.FLAG_SHOW_UI)
      }.onSuccess {
        _analogVolumeLive.value = ((targetStep * 100f) / maxVol).roundToInt()
      }
    }
  }

  fun applyContinuousBrightness(context: Context, level01: Float) {
    val clamped = level01.coerceIn(0.05f, 1f)
    val canWrite = Settings.System.canWrite(context)
    val byteVal = (clamped * 255f).roundToInt().coerceIn(12, 255)
    val prefs =
      if (canWrite) {
        context.applicationContext.getSharedPreferences(BRIGHTNESS_PREFS_NAME, Context.MODE_PRIVATE)
      } else {
        null
      }
    var newlyCapturedMode: Int? = null
    var newlyCapturedByte: Int? = null
    var capturedBaseline = false
    var shouldApply = false
    val callEpoch: Long
    synchronized(stateLock) {
      brightnessSessionEpoch++
      callEpoch = brightnessSessionEpoch
      if (canWrite) {
        if (!hasAttemptedBrightnessBaseline && savedSystemBrightnessMode == null && savedSystemBrightnessByte == null) {
          hasAttemptedBrightnessBaseline = true
          val curMode =
            runCatching {
                Settings.System.getInt(context.contentResolver, Settings.System.SCREEN_BRIGHTNESS_MODE)
              }
              .getOrNull()
          val curByte =
            runCatching {
                Settings.System.getInt(context.contentResolver, Settings.System.SCREEN_BRIGHTNESS)
              }
              .getOrNull()
          savedSystemBrightnessMode = curMode
          savedSystemBrightnessByte = curByte
          newlyCapturedMode = curMode
          newlyCapturedByte = curByte
          capturedBaseline = true
        }
        if (kotlin.math.abs(byteVal - lastAppliedBrightnessByte) >= 4) {
          lastAppliedBrightnessByte = byteVal
          shouldApply = true
        }
      }
    }
    synchronized(brightnessWriteLock) {
      val isStillCurrent = synchronized(stateLock) { brightnessSessionEpoch == callEpoch }
      if (!isStillCurrent) return
      _inAppBrightness.value = clamped
      if (!canWrite) return
      if (capturedBaseline && prefs != null) {
        prefs.edit().apply {
          newlyCapturedMode?.let { putInt(KEY_SAVED_BRIGHTNESS_MODE, it) }
            ?: remove(KEY_SAVED_BRIGHTNESS_MODE)
          newlyCapturedByte?.let { putInt(KEY_SAVED_BRIGHTNESS_BYTE, it) }
            ?: remove(KEY_SAVED_BRIGHTNESS_BYTE)
          apply()
        }
      }
      if (shouldApply) {
        runCatching {
          Settings.System.putInt(
            context.contentResolver,
            Settings.System.SCREEN_BRIGHTNESS_MODE,
            Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL,
          )
          Settings.System.putInt(
            context.contentResolver,
            Settings.System.SCREEN_BRIGHTNESS,
            byteVal,
          )
        }
      }
    }
  }

  private fun dispatchMediaKey(context: Context, keyCode: Int): Boolean {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return false
    val downTime = SystemClock.uptimeMillis()
    val downEvent = KeyEvent(downTime, downTime, KeyEvent.ACTION_DOWN, keyCode, 0)
    val upEvent = KeyEvent(downTime, downTime + 12L, KeyEvent.ACTION_UP, keyCode, 0)
    return runCatching {
        audioManager.dispatchMediaKeyEvent(downEvent)
        audioManager.dispatchMediaKeyEvent(upEvent)
        true
      }
      .getOrDefault(false)
  }

  private fun adjustVolume(context: Context, direction: Int): Boolean {
    val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return false
    return runCatching {
        audioManager.adjustStreamVolume(
          AudioManager.STREAM_MUSIC,
          direction,
          AudioManager.FLAG_SHOW_UI,
        )
        true
      }
      .getOrDefault(false)
  }

  private fun triggerHaptic(context: Context) {
    val vibrator: Vibrator? =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
        manager?.defaultVibrator
      } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
      }
    if (vibrator?.hasVibrator() == true) {
      runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
          vibrator.vibrate(VibrationEffect.createOneShot(45L, VibrationEffect.DEFAULT_AMPLITUDE))
        } else {
          @Suppress("DEPRECATION")
          vibrator.vibrate(45L)
        }
      }
    }
  }
}
