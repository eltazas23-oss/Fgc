package com.example

import android.content.Context
import android.net.Uri
import android.provider.Settings
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageInfo
import androidx.camera.core.ImageProxy
import androidx.test.core.app.ApplicationProvider
import com.example.control.DeviceActionExecutor
import com.example.data.GesturePreferencesRepository
import com.example.model.AppProfile
import com.example.model.CustomGestureTemplate
import com.example.model.DeviceAction
import com.example.model.GestureType
import com.example.model.NormalizedPoint
import com.example.service.AppProfileMonitor
import com.example.service.DetectorCoordinator
import com.example.service.GestureControlAccessibilityService
import com.example.vision.DtwGestureEngine
import com.example.vision.HandModelManager
import com.example.vision.HandModelState
import com.example.vision.HybridGestureAnalyzer
import com.example.vision.LowLightController
import com.example.vision.SensorFusionMonitor
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowLooper

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

  private fun writeMockTfliteTaskZip(dest: File, payloadByte: Byte, includeTfl3Header: Boolean = true) {
    ZipOutputStream(FileOutputStream(dest)).use { zos ->
      zos.setLevel(java.util.zip.Deflater.NO_COMPRESSION)
      zos.putNextEntry(ZipEntry("hand_landmarks_detector.tflite"))
      val payload = ByteArray(120_000) { payloadByte }
      if (includeTfl3Header) {
        payload[0] = 0x18
        payload[1] = 0x00
        payload[2] = 0x00
        payload[3] = 0x00
        payload[4] = 'T'.code.toByte()
        payload[5] = 'F'.code.toByte()
        payload[6] = 'L'.code.toByte()
        payload[7] = '3'.code.toByte()
      }
      zos.write(payload)
      zos.closeEntry()
    }
  }

  @Test
  fun `read string from context`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val appName = context.getString(R.string.app_name)
    assertEquals("GestoCam", appName)
  }

  @Test
  fun `default gesture mappings provide core navigation and media actions`() {
    assertEquals(
      DeviceAction.GLOBAL_BACK,
      GesturePreferencesRepository.defaultActionFor(GestureType.SWIPE_LEFT),
    )
    assertEquals(
      DeviceAction.MEDIA_PLAY_PAUSE,
      GesturePreferencesRepository.defaultActionFor(GestureType.PALM_HOLD),
    )
    assertTrue(GesturePreferencesRepository.defaultEnabledFor(GestureType.SWIPE_DOWN))
  }

  @Test
  fun `preferences repository tracks explicit enable overrides separately from defaults`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      val repo = GesturePreferencesRepository(context)
      repo.resetDefaults()

      val initial = repo.mappingsFlow.first().associateBy { it.gesture }
      val winkDefault = initial[GestureType.BLINK_WINK]!!
      assertFalse(winkDefault.enabled)
      assertFalse(winkDefault.hasExplicitEnabledOverride)

      val (readerAutoEnabled, _) =
        AppProfileMonitor.effectiveMapping(AppProfile.READER, GestureType.BLINK_WINK, winkDefault)
      assertTrue(readerAutoEnabled)

      repo.setGestureEnabled(GestureType.BLINK_WINK, false)
      val afterExplicitToggle = repo.mappingsFlow.first().associateBy { it.gesture }
      val winkExplicitOff = afterExplicitToggle[GestureType.BLINK_WINK]!!
      assertTrue(winkExplicitOff.hasExplicitEnabledOverride)

      val (readerAfterUserOff, _) =
        AppProfileMonitor.effectiveMapping(
          AppProfile.READER,
          GestureType.BLINK_WINK,
          winkExplicitOff,
        )
      assertFalse(readerAfterUserOff)
    }

  @Test
  fun `hand model manager rejects invalid task payload and accepts valid tflite zip`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      HandModelManager.deleteLocalModel(context)

      val badFile = File(context.cacheDir, "corrupt_model.task").apply {
        writeBytes(ByteArray(120_000) { 0x42 })
      }
      HandModelManager.importFromUri(context, Uri.fromFile(badFile))
      assertTrue(HandModelManager.state.value is HandModelState.Error)

      val noMagicFile = File(context.cacheDir, "fake_no_tfl3.task")
      writeMockTfliteTaskZip(noMagicFile, payloadByte = 0x11, includeTfl3Header = false)
      HandModelManager.importFromUri(context, Uri.fromFile(noMagicFile))
      assertTrue(
        "Fake .tflite without TFL3 header must be rejected",
        HandModelManager.state.value is HandModelState.Error,
      )
      assertTrue(
        "refreshState must preserve Error rather than overwriting with NotInstalled",
        HandModelManager.refreshState(context) is HandModelState.Error,
      )

      val validTaskFile = File(context.cacheDir, "valid_hand_landmarker.task")
      writeMockTfliteTaskZip(validTaskFile, payloadByte = 0x11, includeTfl3Header = true)
      val prevGen = HandModelManager.modelGeneration
      HandModelManager.importFromUri(context, Uri.fromFile(validTaskFile))
      assertTrue(HandModelManager.state.value is HandModelState.Ready)
      assertTrue(HandModelManager.modelGeneration > prevGen)

      HandModelManager.deleteLocalModel(context)
    }

  @Test
  fun `pooled upright extractor keeps leased roi bitmap unrecycled until late release after recycle`() {
    val extractor = com.example.vision.PooledUprightExtractor()
    val dummyUpright =
      android.graphics.Bitmap.createBitmap(320, 240, android.graphics.Bitmap.Config.ARGB_8888)
    val roiPair =
      extractor.acquireZoomedRoiBitmap(
        dummyUpright,
        com.example.model.NormalizedRect(0.2f, 0.2f, 0.6f, 0.6f),
      )
    val roiBitmap = roiPair!!.first
    assertFalse(roiBitmap.isRecycled)

    // Recycling pool while MediaPipe still holds a lease must NOT recycle the leased bitmap early
    extractor.recycle()
    assertFalse(roiBitmap.isRecycled)

    // Once MediaPipe closes inputImage and invokes releaseRoiBitmap, it is recycled immediately
    extractor.releaseRoiBitmap(roiBitmap)
    assertTrue(roiBitmap.isRecycled)
    dummyUpright.recycle()
  }

  @Test
  fun `detector coordinator centralizes user stopped state cleanly`() {
    com.example.service.DetectorCoordinator.setUserStoppedDetector(true)
    assertTrue(com.example.service.DetectorCoordinator.userStoppedDetector.value)
    com.example.service.DetectorCoordinator.setBackgroundServiceRunning(true)
    assertFalse(com.example.service.DetectorCoordinator.userStoppedDetector.value)
    com.example.service.DetectorCoordinator.setBackgroundServiceRunning(false)
    com.example.service.DetectorCoordinator.setUserStoppedDetector(false)
  }

  @Test
  fun `hand model manager loads direct byte buffer and delete cleans temp files`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      HandModelManager.deleteLocalModel(context)

      val validTaskFile = File(context.cacheDir, "buffer_test_hand_landmarker.task")
      writeMockTfliteTaskZip(validTaskFile, payloadByte = 0x2A, includeTfl3Header = true)
      HandModelManager.importFromUri(context, Uri.fromFile(validTaskFile))

      val buffer = HandModelManager.loadModelBuffer(context)
      assertTrue(buffer != null && buffer.isDirect && buffer.remaining() > 100_000)

      val staleTemp = File(File(context.filesDir, "models"), "hand_landmarker.task.tmp").apply {
        writeBytes(ByteArray(32))
      }
      assertTrue(staleTemp.exists())

      val genBeforeDelete = HandModelManager.modelGeneration
      HandModelManager.deleteLocalModel(context)
      assertFalse(staleTemp.exists())
      assertTrue(HandModelManager.modelGeneration > genBeforeDelete)
      assertEquals(null, HandModelManager.loadModelBuffer(context))
    }

  @Test
  fun `device action executor distinguishes pointer drag from sandbox navigation scrolls`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      val eventsCollector = mutableListOf<com.example.model.GestureEvent>()
      val collectJob =
        launch(Dispatchers.Unconfined) {
          com.example.control.DeviceActionExecutor.events.collect { eventsCollector.add(it) }
        }
      try {
        com.example.control.DeviceActionExecutor.startPointerDrag(
          context = context,
          pos = com.example.model.NormalizedPoint(0.5f, 0.5f),
          pointerMode = com.example.model.PointerMode.HAND_POINTER,
          hapticEnabled = false,
          activeProfile = AppProfile.GENERAL,
        )
        val dragEvent = eventsCollector.last()
        assertEquals(DeviceAction.TOUCH_SCROLL_DOWN, dragEvent.action)
        assertFalse(dragEvent.countsTowardSandboxNav)

        val scrollEvent =
          com.example.control.DeviceActionExecutor.execute(
            context = context,
            gesture = GestureType.SWIPE_DOWN,
            action = DeviceAction.TOUCH_SCROLL_DOWN,
            source = com.example.model.DetectionSource.POSE_HAND,
            confidence = 0.9f,
            hapticEnabled = false,
            activeProfile = AppProfile.GENERAL,
          )
        assertTrue(scrollEvent.countsTowardSandboxNav)
      } finally {
        collectJob.cancel()
      }
    }

  @Test
  fun `low light controller handles null camera and reset cleanly`() {
    val controller = com.example.vision.LowLightController()
    controller.updateLuminance(camera = null, meanLuma = 0.1f, enabled = true)
    controller.updateLuminance(camera = null, meanLuma = 0.1f, enabled = false)
    controller.reset()
    assertEquals(0, controller.currentEvIndex)
    assertFalse(controller.isLowLightBoostActive)
  }

  @Test
  fun `app profile monitor init ignores dynamic app package name`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    AppProfileMonitor.init(context)
    AppProfileMonitor.onForegroundPackageChanged("com.spotify.music")
    assertEquals(AppProfile.MUSIC, AppProfileMonitor.detectedProfile.value)

    AppProfileMonitor.onForegroundPackageChanged(context.packageName)
    assertEquals(AppProfile.MUSIC, AppProfileMonitor.detectedProfile.value)
  }

  @Test
  fun `detector coordinator updates soft pause and camera error reliably`() {
    val coordinator = com.example.service.DetectorCoordinator
    coordinator.setUserSoftPaused(true)
    assertTrue(coordinator.telemetry.value.isUserSoftPaused)
    coordinator.toggleUserSoftPause()
    assertFalse(coordinator.telemetry.value.isUserSoftPaused)

    coordinator.reportCameraError("Test error")
    assertEquals("Test error", coordinator.cameraError.value)
    coordinator.reportCameraError(null)
    assertEquals(null, coordinator.cameraError.value)
  }

  @Test
  fun `preferences repository caps custom templates and truncates long names`() = runBlocking {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val repo = GesturePreferencesRepository(context)
    repo.resetDefaults()

    val validPoints =
      DtwGestureEngine.normalizeAndResample(
        (0..10).map { i -> NormalizedPoint(0.1f + i * 0.07f, 0.2f + (i % 3) * 0.15f) }
      )
    val countToInsert = GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES + 4
    for (i in 1..countToInsert) {
      repo.saveCustomTemplate(
        CustomGestureTemplate(
          id = "tpl_$i",
          name = "NombreMuyLargoParaPlantillaPersonalizada_$i",
          points = validPoints,
          action = DeviceAction.GLOBAL_HOME,
        )
      )
    }

    val stored = repo.customTemplatesFlow.first()
    assertEquals(GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES, stored.size)
    assertTrue(stored.all { it.name.length <= GesturePreferencesRepository.MAX_TEMPLATE_NAME_LENGTH })
    repo.resetDefaults()
  }

  @Test
  fun `device action executor reports executedGlobally false when accessibility disconnected`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val globalEvent =
      DeviceActionExecutor.execute(
        context = context,
        gesture = GestureType.SWIPE_LEFT,
        action = DeviceAction.GLOBAL_BACK,
        source = com.example.model.DetectionSource.POSE_HAND,
        confidence = 0.9f,
        hapticEnabled = false,
      )
    assertFalse(globalEvent.executedGlobally)
    assertTrue(globalEvent.statusMessage.contains("Accesibilidad"))
  }

  @Test
  fun `device action executor restores saved brightness mode and value on clear`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val app = context as android.app.Application
    shadowOf(app).grantPermissions(android.Manifest.permission.WRITE_SETTINGS)
    val resolver = context.contentResolver
    Settings.System.putInt(
      resolver,
      Settings.System.SCREEN_BRIGHTNESS_MODE,
      Settings.System.SCREEN_BRIGHTNESS_MODE_AUTOMATIC,
    )
    Settings.System.putInt(resolver, Settings.System.SCREEN_BRIGHTNESS, 142)

    if (Settings.System.canWrite(context)) {
      DeviceActionExecutor.applyContinuousBrightness(context, 0.85f)
      assertEquals(
        Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL,
        Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS_MODE),
      )

      DeviceActionExecutor.clearInAppBrightness(context)
      assertNull(DeviceActionExecutor.inAppBrightness.value)
      assertEquals(
        Settings.System.SCREEN_BRIGHTNESS_MODE_AUTOMATIC,
        Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS_MODE),
      )
      assertEquals(142, Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS))
    } else {
      DeviceActionExecutor.applyContinuousBrightness(context, 0.85f)
      assertNotNull(DeviceActionExecutor.inAppBrightness.value)
      DeviceActionExecutor.clearInAppBrightness(context)
      assertNull(DeviceActionExecutor.inAppBrightness.value)
    }
  }

  @Test
  fun `accessibility service onInterrupt notifies drag cancellation listener`() {
    val controller = Robolectric.buildService(GestureControlAccessibilityService::class.java)
    val service = controller.create().get()
    val cancelled = AtomicBoolean(false)
    GestureControlAccessibilityService.onDragCancelledListener = { cancelled.set(true) }
    try {
      service.simulateActiveDragForTest()
      service.onInterrupt()
      ShadowLooper.runUiThreadTasksIncludingDelayedTasks()
      assertTrue("onInterrupt must notify drag cancellation listener", cancelled.get())
    } finally {
      GestureControlAccessibilityService.onDragCancelledListener = null
      controller.destroy()
    }
  }

  @Test
  fun `low light controller configureImageAnalysisExtender tolerates missing characteristics`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val controller = LowLightController()
    val builder = ImageAnalysis.Builder()
    controller.configureImageAnalysisExtender(
      builder = builder,
      enabled = true,
      context = context,
      preferFrontCamera = true,
    )
    assertNotNull(builder.build())
  }

  @Test
  fun `detector coordinator attachPreviewSurface null does not bump bind generation`() {
    val genBefore = DetectorCoordinator.currentBindGeneration()
    DetectorCoordinator.attachPreviewSurface(null)
    assertEquals(genBefore, DetectorCoordinator.currentBindGeneration())
  }

  @Test
  fun `hybrid gesture analyzer always closes imageProxy even when exception is thrown`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { throw IllegalStateException("Synthetic settings boom") },
        customTemplatesProvider = { emptyList() },
        onTelemetry = {},
        onGestureDetected = {},
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )

    val closed = AtomicBoolean(false)
    val throwingProxy =
      object : ImageProxy {
        override fun close() {
          closed.set(true)
        }

        override fun getCropRect() = android.graphics.Rect()
        override fun setCropRect(rect: android.graphics.Rect?) = Unit
        override fun getFormat(): Int = 1
        override fun getHeight(): Int = 480
        override fun getWidth(): Int = 640
        override fun getPlanes(): Array<ImageProxy.PlaneProxy> = emptyArray()
        override fun getImageInfo(): ImageInfo =
          object : ImageInfo {
            override fun getTagBundle() = androidx.camera.core.impl.TagBundle.emptyBundle()
            override fun getTimestamp(): Long = 100L
            override fun getRotationDegrees(): Int = 0
            override fun populateExifData(exifBuilder: androidx.camera.core.impl.utils.ExifData.Builder) = Unit
          }

        @androidx.camera.core.ExperimentalGetImage
        override fun getImage(): android.media.Image? = null
        override fun toBitmap(): android.graphics.Bitmap =
          android.graphics.Bitmap.createBitmap(10, 10, android.graphics.Bitmap.Config.ARGB_8888)
      }

    try {
      analyzer.analyze(throwingProxy)
    } catch (_: Throwable) {
      // Expected if analyzer rethrows or catches; close must always run
    } finally {
      analyzer.close()
    }
    assertTrue("ImageProxy must always be closed even on analyzer error", closed.get())
  }

  @Test
  fun `pooled upright extractor recycles prior fallback bitmap on replacement and pool recycle`() {
    val extractor = com.example.vision.PooledUprightExtractor()
    val allocatedBitmaps = mutableListOf<android.graphics.Bitmap>()
    val fallbackProxy =
      object : ImageProxy {
        override fun close() = Unit
        override fun getCropRect() = android.graphics.Rect()
        override fun setCropRect(rect: android.graphics.Rect?) = Unit
        override fun getFormat(): Int = android.graphics.ImageFormat.YUV_420_888
        override fun getHeight(): Int = 120
        override fun getWidth(): Int = 160
        override fun getPlanes(): Array<ImageProxy.PlaneProxy> = emptyArray()
        override fun getImageInfo(): ImageInfo =
          object : ImageInfo {
            override fun getTagBundle() = androidx.camera.core.impl.TagBundle.emptyBundle()
            override fun getTimestamp(): Long = 200L
            override fun getRotationDegrees(): Int = 0
            override fun populateExifData(exifBuilder: androidx.camera.core.impl.utils.ExifData.Builder) = Unit
          }

        @androidx.camera.core.ExperimentalGetImage
        override fun getImage(): android.media.Image? = null
        override fun toBitmap(): android.graphics.Bitmap =
          android.graphics.Bitmap.createBitmap(160, 120, android.graphics.Bitmap.Config.ARGB_8888)
            .also { allocatedBitmaps.add(it) }
      }

    val bmp1 = extractor.acquireUprightBitmap(fallbackProxy, rotationDegrees = 0, mirrorHorizontal = false)!!
    assertFalse(bmp1.isRecycled)
    assertFalse(allocatedBitmaps[0].isRecycled)
    extractor.releaseUprightBitmap(bmp1)

    val bmp2 = extractor.acquireUprightBitmap(fallbackProxy, rotationDegrees = 0, mirrorHorizontal = false)!!
    assertEquals(2, allocatedBitmaps.size)
    assertTrue("Replaced raw fallback bitmap must be recycled immediately", allocatedBitmaps[0].isRecycled)
    assertFalse(allocatedBitmaps[1].isRecycled)
    assertFalse(bmp2.isRecycled)

    extractor.releaseUprightBitmap(bmp2)
    extractor.recycle()
    assertTrue("Final raw fallback bitmap must be recycled when extractor recycles", allocatedBitmaps[1].isRecycled)
    assertTrue("Pooled upright bitmap must be recycled when extractor recycles", bmp1.isRecycled)
  }

  @Test
  fun `preferences repository preserves existing templates and rejects overflow atomically`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      val repo = GesturePreferencesRepository(context)
      repo.resetDefaults()

      val validPoints =
        DtwGestureEngine.normalizeAndResample(
          (0..10).map { i -> NormalizedPoint(0.1f + i * 0.07f, 0.2f + (i % 3) * 0.15f) }
        )

      for (i in 1..GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES) {
        val inserted =
          repo.saveCustomTemplate(
            CustomGestureTemplate(
              id = "keep_$i",
              name = "Gesto $i",
              points = validPoints,
              action = DeviceAction.GLOBAL_HOME,
            )
          )
        assertTrue("Template $i within cap should succeed", inserted)
      }

      val overflowSaved =
        repo.saveCustomTemplate(
          CustomGestureTemplate(
            id = "overflow_tpl",
            name = "Overflow",
            points = validPoints,
            action = DeviceAction.GLOBAL_BACK,
          )
        )
      assertFalse("Template beyond MAX_CUSTOM_TEMPLATES must be rejected", overflowSaved)

      val stored = repo.customTemplatesFlow.first()
      assertEquals(GesturePreferencesRepository.MAX_CUSTOM_TEMPLATES, stored.size)
      assertTrue("Original first template must not be evicted", stored.any { it.id == "keep_1" })
      assertFalse("Rejected overflow template must not be stored", stored.any { it.id == "overflow_tpl" })

      val updatedExisting =
        repo.saveCustomTemplate(
          CustomGestureTemplate(
            id = "keep_1",
            name = "Gesto 1 Editado",
            points = validPoints,
            action = DeviceAction.GLOBAL_RECENTS,
          )
        )
      assertTrue("Updating existing template at cap must succeed", updatedExisting)
      assertEquals("Gesto 1 Editado", repo.customTemplatesFlow.first().first { it.id == "keep_1" }.name)
      repo.resetDefaults()
    }

  @Test
  fun `device action executor restores persisted brightness backup after simulated restart`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val app = context as android.app.Application
    shadowOf(app).grantPermissions(android.Manifest.permission.WRITE_SETTINGS)
    val resolver = context.contentResolver
    Settings.System.putInt(
      resolver,
      Settings.System.SCREEN_BRIGHTNESS_MODE,
      Settings.System.SCREEN_BRIGHTNESS_MODE_AUTOMATIC,
    )
    Settings.System.putInt(resolver, Settings.System.SCREEN_BRIGHTNESS, 142)

    if (!Settings.System.canWrite(context)) return

    DeviceActionExecutor.applyContinuousBrightness(context, 0.85f)
    assertEquals(
      Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL,
      Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS_MODE),
    )

    // Simulate process kill: wipe in-memory backup fields and _inAppBrightness while prefs stay intact
    DeviceActionExecutor::class.java.getDeclaredField("savedSystemBrightnessMode").apply {
      isAccessible = true
      set(DeviceActionExecutor, null)
    }
    DeviceActionExecutor::class.java.getDeclaredField("savedSystemBrightnessByte").apply {
      isAccessible = true
      set(DeviceActionExecutor, null)
    }
    val inAppField =
      DeviceActionExecutor::class.java.getDeclaredField("_inAppBrightness").apply {
        isAccessible = true
      }
    @Suppress("UNCHECKED_CAST")
    (inAppField.get(DeviceActionExecutor) as kotlinx.coroutines.flow.MutableStateFlow<Float?>).value =
      null

    DeviceActionExecutor.restorePersistedBrightnessIfNeeded(context)
    assertEquals(
      Settings.System.SCREEN_BRIGHTNESS_MODE_AUTOMATIC,
      Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS_MODE),
    )
    assertEquals(142, Settings.System.getInt(resolver, Settings.System.SCREEN_BRIGHTNESS))
    val prefs =
      context.getSharedPreferences("gestocam_brightness_backup", Context.MODE_PRIVATE)
    assertFalse(prefs.contains("saved_brightness_mode"))
    assertFalse(prefs.contains("saved_brightness_byte"))
  }

  @Test
  fun `accessibility service stationary drag keepalive continues stroke on schedule and cancels on interrupt`() {
    val controller = Robolectric.buildService(GestureControlAccessibilityService::class.java)
    val service = controller.create().get()
    service.onServiceConnectedForTest()
    val cancelled = AtomicBoolean(false)
    GestureControlAccessibilityService.onDragCancelledListener = { cancelled.set(true) }
    try {
      val initialStroke =
        android.accessibilityservice.GestureDescription.StrokeDescription(
          android.graphics.Path().apply { moveTo(120f, 240f) },
          0L,
          35L,
          true,
        )
      service.scheduleKeepaliveForTest(initialStroke)
      assertTrue(service.isDragSessionActiveForTest())
      // Before DRAG_KEEPALIVE_DELAY_MS (85ms), keepalive hasn't fired yet
      ShadowLooper.idleMainLooper(40, java.util.concurrent.TimeUnit.MILLISECONDS)
      assertEquals(0, shadowOf(service).gesturesDispatched.size)
      assertTrue(service.isDragSessionActiveForTest())
      assertFalse(cancelled.get())

      // Advancing past 85ms fires keepalive continuation stroke cleanly while keeping drag active
      ShadowLooper.idleMainLooper(60, java.util.concurrent.TimeUnit.MILLISECONDS)
      assertEquals(1, shadowOf(service).gesturesDispatched.size)
      assertTrue("Keepalive tick must keep drag session active", service.isDragSessionActiveForTest())
      assertFalse(cancelled.get())

      // Interrupting cancels drag session and notifies cancellation listener
      service.onInterrupt()
      ShadowLooper.runUiThreadTasksIncludingDelayedTasks()
      assertTrue("onInterrupt must cancel drag session and notify listener", cancelled.get())
      assertFalse(service.isDragSessionActiveForTest())

      // If service cannot dispatch gestures, firing keepalive must cleanly cancel drag rather than dangling
      cancelled.set(false)
      shadowOf(service).setCanDispatchGestures(false)
      service.scheduleKeepaliveForTest(initialStroke)
      assertTrue(service.isDragSessionActiveForTest())
      ShadowLooper.idleMainLooper(120, java.util.concurrent.TimeUnit.MILLISECONDS)
      assertTrue("Failed keepalive dispatch must cleanly cancel active drag", cancelled.get())
      assertFalse(service.isDragSessionActiveForTest())
    } finally {
      GestureControlAccessibilityService.onDragCancelledListener = null
      service.onUnbind(null)
      controller.destroy()
    }
  }

  @Test
  fun `hybrid analyzer enters standby watchdog with pointer and analog modes enabled and suppresses overlapping gestures`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    var activeSettings =
      com.example.model.CalibrationSettings(
        adaptivePowerWatchdog = true,
        pointerMode = com.example.model.PointerMode.HAND_POINTER,
        analogControlMode = com.example.model.AnalogControlMode.ROTARY_VOLUME,
        enableMediaPipeEngine = false,
        enablePoseEngine = false,
        enableFaceEngine = true,
        enableOpticalEngine = false,
        enableYuvSegmentation = false,
        wakeGestureGuardEnabled = false,
        cooldownMs = 100,
      )
    val emittedGestures = mutableListOf<GestureType>()
    val analogUpdates = mutableListOf<Pair<com.example.model.AnalogControlMode, Float>>()
    val pointerEvents = mutableListOf<NormalizedPoint?>()
    var latestTelemetry: com.example.model.DetectorTelemetry? = null

    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { activeSettings },
        customTemplatesProvider = { emptyList() },
        actionForGestureProvider = { g ->
          when (g) {
            GestureType.HEAD_TURN_RIGHT,
            GestureType.BLINK_WINK,
            GestureType.SWIPE_RIGHT,
            GestureType.PINCH_TAP -> DeviceAction.MEDIA_NEXT
            else -> DeviceAction.NONE
          }
        },
        onTelemetry = { latestTelemetry = it },
        onGestureDetected = { emittedGestures.add(it.gesture) },
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { mode, level -> analogUpdates.add(mode to level) },
        onPointerPositionUpdated = { pos, _, _, _ -> pointerEvents.add(pos) },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )

    try {
      // 1. Verify Standby Watchdog triggers after idle timeout even with PointerMode + AnalogControlMode active,
      // and rotated frame dimensions (640x480 @ 90 deg -> 480x640) propagate to telemetry.
      fun buildDummyProxy(rotation: Int): ImageProxy =
        object : ImageProxy {
          override fun close() = Unit
          override fun getCropRect() = android.graphics.Rect()
          override fun setCropRect(rect: android.graphics.Rect?) = Unit
          override fun getFormat(): Int = 1
          override fun getHeight(): Int = 480
          override fun getWidth(): Int = 640
          override fun getPlanes(): Array<ImageProxy.PlaneProxy> = emptyArray()
          override fun getImageInfo(): ImageInfo =
            object : ImageInfo {
              override fun getTagBundle() = androidx.camera.core.impl.TagBundle.emptyBundle()
              override fun getTimestamp(): Long = 500L
              override fun getRotationDegrees(): Int = rotation
              override fun populateExifData(exifBuilder: androidx.camera.core.impl.utils.ExifData.Builder) = Unit
            }

          @androidx.camera.core.ExperimentalGetImage
          override fun getImage(): android.media.Image? = null
          override fun toBitmap(): android.graphics.Bitmap =
            android.graphics.Bitmap.createBitmap(640, 480, android.graphics.Bitmap.Config.ARGB_8888)
        }

      analyzer.analyze(buildDummyProxy(rotation = 90))
      org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(6000))
      analyzer.analyze(buildDummyProxy(rotation = 90))

      assertEquals(
        com.example.model.PipelineStage.STANDBY_WATCHDOG,
        latestTelemetry?.pipelineStage,
      )
      assertEquals(480, latestTelemetry?.frameWidth)
      assertEquals(640, latestTelemetry?.frameHeight)

      // 2. While ROTARY_VOLUME is engaged, swipes/pinch must be suppressed
      activeSettings =
        activeSettings.copy(
          pointerMode = com.example.model.PointerMode.OFF,
          analogControlMode = com.example.model.AnalogControlMode.ROTARY_VOLUME,
        )
      val pts = List(21) { NormalizedPoint(0.2f, 0.5f) }
      val pts3d = List(21) { com.example.vision.Landmark3D(0.2f, 0.5f, 0f) }
      fun makeMpOut(x: Float, wristDeg: Float) =
        com.example.vision.MediaPipeFrameOutput(
          analysis =
            com.example.vision.HandPoseAnalysis(
              points21 = pts,
              landmarks3d = pts3d,
              worldLandmarks3d = pts3d,
              bounds = com.example.model.NormalizedRect(0.1f, 0.3f, 0.5f, 0.7f),
              primaryIndexTip = NormalizedPoint(x, 0.5f),
              pinchRatio = 0.8f,
              isPinched = false,
              fingerCount = 4,
              staticPose = null,
              staticPoseLabel = null,
              wristAngleRad = Math.toRadians(wristDeg.toDouble()).toFloat(),
              wristAngleDeg = wristDeg,
              avgZ = -0.05f,
              palmSpan = 0.2f,
            ),
          secondaryHandPoints = emptyList(),
          handsDetectedCount = 1,
          primaryHandSide = "Der.",
          stableStaticGesture = null,
          airPushDetected = false,
          bimanualGesture = null,
        )

      analyzer.handleMediaPipeOutputForTest(makeMpOut(0.20f, -15f), activeSettings, nowMs = 7000L)
      analyzer.handleMediaPipeOutputForTest(makeMpOut(0.42f, 10f), activeSettings, nowMs = 7080L)
      analyzer.handleMediaPipeOutputForTest(makeMpOut(0.68f, 35f), activeSettings, nowMs = 7160L)
      assertTrue("Rotary analog mode should emit continuous updates", analogUpdates.isNotEmpty())
      assertTrue("Swipes/pinch must be suppressed while rotary volume is active", emittedGestures.isEmpty())

      // 3. In HEAD_HAND_FUSION mode, head steering must suppress HEAD_TURN_RIGHT & BLINK_WINK
      activeSettings =
        activeSettings.copy(
          pointerMode = com.example.model.PointerMode.HEAD_HAND_FUSION,
          analogControlMode = com.example.model.AnalogControlMode.OFF,
        )
      analyzer.handleFaceSignals(
        yaw = 32f,
        pitch = 2f,
        roll = 0f,
        leftEye = 0.1f,
        rightEye = 0.9f,
        settings = activeSettings,
        nowMs = 8000L,
      )
      analyzer.handleFaceSignals(
        yaw = 34f,
        pitch = 2f,
        roll = 0f,
        leftEye = 0.1f,
        rightEye = 0.9f,
        settings = activeSettings,
        nowMs = 8320L,
      )
      assertFalse(emittedGestures.contains(GestureType.HEAD_TURN_RIGHT))
      assertFalse(emittedGestures.contains(GestureType.BLINK_WINK))
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `sensor fusion monitor decays gyro speed over elapsed time and handles idempotent start stop`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val monitor = SensorFusionMonitor(context)
    monitor.start()
    monitor.start()

    val t0 = android.os.SystemClock.elapsedRealtime()
    monitor.recordGyroMagnitudeForTest(2.6f, t0)
    assertTrue(
      "Burst gyro speed must register immediately above threshold",
      monitor.gyroAngularSpeedRadSec > 0.85f,
    )

    // Without new sensor events (e.g. hardware batching pause), speed decays exponentially
    org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(320))
    val decayedSpeed = monitor.gyroAngularSpeedRadSec
    assertTrue("Gyro speed must decay over time ($decayedSpeed)", decayedSpeed in 0.05f..0.85f)

    // Beyond stale window (900ms), speed resets cleanly to 0
    org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(700))
    assertEquals(0f, monitor.gyroAngularSpeedRadSec, 0.0001f)

    monitor.stop()
    monitor.stop()
    assertEquals(0f, monitor.gyroAngularSpeedRadSec, 0.0001f)
  }

  @Test
  fun `hybrid analyzer preserves initial soft pause and ignores throttled frames in FPS accounting`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val pauseCallbacks = mutableListOf<Boolean>()
    val telemetryList = mutableListOf<com.example.model.DetectorTelemetry>()
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = {
          com.example.model.CalibrationSettings(
            fpsMode = com.example.model.AnalysisFpsMode.BALANCED, // 66ms interval
            enableMediaPipeEngine = false,
            enablePoseEngine = false,
            enableFaceEngine = false,
            enableOpticalEngine = false,
            enableYuvSegmentation = false,
          )
        },
        customTemplatesProvider = { emptyList() },
        onTelemetry = { telemetryList.add(it) },
        onGestureDetected = {},
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
        initialSoftPaused = true,
        onSoftPauseChanged = { pauseCallbacks.add(it) },
      )

    fun buildDummyProxy(): ImageProxy =
      object : ImageProxy {
        override fun close() = Unit
        override fun getCropRect() = android.graphics.Rect()
        override fun setCropRect(rect: android.graphics.Rect?) = Unit
        override fun getFormat(): Int = 1
        override fun getHeight(): Int = 480
        override fun getWidth(): Int = 640
        override fun getPlanes(): Array<ImageProxy.PlaneProxy> = emptyArray()
        override fun getImageInfo(): ImageInfo =
          object : ImageInfo {
            override fun getTagBundle() = androidx.camera.core.impl.TagBundle.emptyBundle()
            override fun getTimestamp(): Long = 100L
            override fun getRotationDegrees(): Int = 0
            override fun populateExifData(exifBuilder: androidx.camera.core.impl.utils.ExifData.Builder) = Unit
          }

        @androidx.camera.core.ExperimentalGetImage
        override fun getImage(): android.media.Image? = null
        override fun toBitmap(): android.graphics.Bitmap =
          android.graphics.Bitmap.createBitmap(640, 480, android.graphics.Bitmap.Config.ARGB_8888)
      }

    try {
      assertTrue(analyzer.isSoftPaused())
      // Unpause so balanced 15fps (66ms) interval applies
      assertFalse(analyzer.toggleUserSoftPause())
      assertEquals(listOf(false), pauseCallbacks)

      // Advance 1s to roll FPS window after toggle telemetry, then send 1 accepted + 2 throttled frames
      org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(1050))
      val beforeCount = telemetryList.size
      analyzer.analyze(buildDummyProxy())
      // Within 66ms interval -> throttled and must NOT emit telemetry or inflate FPS window
      org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(15))
      analyzer.analyze(buildDummyProxy())
      org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(15))
      analyzer.analyze(buildDummyProxy())

      assertEquals(
        "Throttled frames must not emit extra telemetry",
        beforeCount + 1,
        telemetryList.size,
      )
      assertEquals(1, telemetryList.last().fps)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `mediapipe hand engine beginClose aborts pending load even when valid model exists`() =
    runBlocking {
      val context = ApplicationProvider.getApplicationContext<Context>()
      HandModelManager.deleteLocalModel(context)
      val validTaskFile = File(context.cacheDir, "begin_close_test.task")
      writeMockTfliteTaskZip(validTaskFile, payloadByte = 0x33, includeTfl3Header = true)
      HandModelManager.importFromUri(context, Uri.fromFile(validTaskFile))

      val engine = com.example.vision.MediaPipeHandEngine()
      engine.beginClose()
      assertFalse("beginClose must abort ensureLoaded cleanly", engine.ensureLoaded(context))
      assertFalse(engine.isReady())
      engine.close()
      HandModelManager.deleteLocalModel(context)
    }

  @Test
  fun `detector coordinator handles recoverable and fatal camera states and preserves soft pause across screen sleep`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    shadowOf(context.applicationContext as android.app.Application)
      .grantPermissions(android.Manifest.permission.CAMERA)
    val coordinator = DetectorCoordinator
    coordinator.setBackgroundServiceRunning(false)
    coordinator.setUserStoppedDetector(false)

    val lifecycleRegistryOwner =
      object : androidx.lifecycle.LifecycleOwner {
        val registry = androidx.lifecycle.LifecycleRegistry(this).apply {
          currentState = androidx.lifecycle.Lifecycle.State.STARTED
        }
        override val lifecycle: androidx.lifecycle.Lifecycle
          get() = registry
      }

    try {
      // 1. Recoverable interruption errors set isCameraYielded and recover cleanly on OPEN
      coordinator.handleCameraStateForTest(
        context,
        lifecycleRegistryOwner,
        androidx.camera.core.CameraState.create(
          androidx.camera.core.CameraState.Type.PENDING_OPEN,
          androidx.camera.core.CameraState.StateError.create(
            androidx.camera.core.CameraState.ERROR_OTHER_RECOVERABLE_ERROR
          ),
        ),
      )
      assertTrue(coordinator.isCameraYielded.value)
      assertNotNull(coordinator.cameraError.value)

      coordinator.handleCameraStateForTest(
        context,
        lifecycleRegistryOwner,
        androidx.camera.core.CameraState.create(androidx.camera.core.CameraState.Type.OPEN),
      )
      assertFalse(coordinator.isCameraYielded.value)
      assertNull(coordinator.cameraError.value)

      // 2. Transient bind failure during recovery keeps isCameraYielded true and schedules retry
      coordinator.handleBindFailureForTest(
        context = context,
        lifecycleOwner = lifecycleRegistryOwner,
        error = IllegalStateException("Camera HAL busy"),
        isRecovery = true,
        wasYielded = true,
      )
      assertTrue(
        "Transient bind failure during recovery must preserve yielded state for auto-retry",
        coordinator.isCameraYielded.value,
      )
      assertTrue(
        "Transient bind failure must schedule delayed recovery",
        coordinator.hasPendingCameraRecoveryForTest(),
      )

      // 3. Fatal camera error schedules bounded retries then settles cleanly when exhausted
      val fatalState =
        androidx.camera.core.CameraState.create(
          androidx.camera.core.CameraState.Type.CLOSED,
          androidx.camera.core.CameraState.StateError.create(
            androidx.camera.core.CameraState.ERROR_CAMERA_FATAL_ERROR
          ),
        )
      coordinator.handleCameraStateForTest(context, lifecycleRegistryOwner, fatalState)
      assertTrue("First fatal error within retry budget must schedule retry", coordinator.isCameraYielded.value)
      assertTrue(coordinator.hasPendingCameraRecoveryForTest())

      coordinator.handleCameraStateForTest(context, lifecycleRegistryOwner, fatalState)
      assertFalse("Exhausted fatal error retries must clear yielded flag", coordinator.isCameraYielded.value)
      assertFalse(coordinator.isDetectorActive.value)
      assertFalse(coordinator.hasPendingCameraRecoveryForTest())
      assertNotNull(coordinator.cameraError.value)

      // 4. Soft-pause state survives hardware screen-off sleep telemetry
      coordinator.setUserSoftPaused(true)
      coordinator.onScreenOffHardwareSleep(context, lifecycleRegistryOwner)
      assertTrue(
        "Screen-off sleep telemetry must preserve user soft-pause flag",
        coordinator.telemetry.value.isUserSoftPaused,
      )
    } finally {
      coordinator.setUserStoppedDetector(true)
      coordinator.unbindCamera(context)
      coordinator.reportCameraError(null)
    }
  }

  @Test
  fun `detector coordinator aborts recovery retries when camera permission is revoked`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    shadowOf(context.applicationContext as android.app.Application)
      .denyPermissions(android.Manifest.permission.CAMERA)
    val coordinator = DetectorCoordinator
    coordinator.setBackgroundServiceRunning(false)
    coordinator.setUserStoppedDetector(false)

    val lifecycleRegistryOwner =
      object : androidx.lifecycle.LifecycleOwner {
        val registry = androidx.lifecycle.LifecycleRegistry(this).apply {
          currentState = androidx.lifecycle.Lifecycle.State.STARTED
        }
        override val lifecycle: androidx.lifecycle.Lifecycle
          get() = registry
      }

    try {
      coordinator.handleBindFailureForTest(
        context = context,
        lifecycleOwner = lifecycleRegistryOwner,
        error = SecurityException("Camera permission revoked"),
        isRecovery = true,
        wasYielded = true,
      )
      assertFalse(
        "Missing CAMERA permission must stop recovery retry scheduling",
        coordinator.hasPendingCameraRecoveryForTest(),
      )
      assertFalse(coordinator.isCameraYielded.value)
      assertFalse(coordinator.isDetectorActive.value)
      assertNotNull(coordinator.cameraError.value)
    } finally {
      coordinator.setUserStoppedDetector(true)
      coordinator.unbindCamera(context)
      coordinator.reportCameraError(null)
    }
  }

  @Test
  fun `app profile monitor enforces explicit NONE override even when user enabled gesture`() {
    val userEnabledBlink =
      com.example.model.GestureMappingConfig(
        gesture = GestureType.BLINK_WINK,
        enabled = true,
        action = DeviceAction.GLOBAL_BACK,
        hasExplicitEnabledOverride = true,
      )

    val (shortVideoEnabled, shortVideoAction) =
      AppProfileMonitor.effectiveMapping(AppProfile.SHORT_VIDEO, GestureType.BLINK_WINK, userEnabledBlink)
    assertFalse("SHORT_VIDEO disables BLINK_WINK via explicit NONE", shortVideoEnabled)
    assertEquals(DeviceAction.NONE, shortVideoAction)

    val (musicEnabled, musicAction) =
      AppProfileMonitor.effectiveMapping(AppProfile.MUSIC, GestureType.BLINK_WINK, userEnabledBlink)
    assertFalse("MUSIC disables BLINK_WINK via explicit NONE", musicEnabled)
    assertEquals(DeviceAction.NONE, musicAction)

    val (readerEnabled, readerAction) =
      AppProfileMonitor.effectiveMapping(AppProfile.READER, GestureType.BLINK_WINK, userEnabledBlink)
    assertTrue("READER maps BLINK_WINK and honors user enabled override", readerEnabled)
    assertEquals(DeviceAction.TOUCH_SCROLL_DOWN, readerAction)
  }

  @Test
  fun `dtw engine and analyzer accept slow deliberate L-shaped custom gestures`() {
    val slowLPoints =
      listOf(
        NormalizedPoint(0.25f, 0.20f),
        NormalizedPoint(0.25f, 0.30f),
        NormalizedPoint(0.25f, 0.42f),
        NormalizedPoint(0.25f, 0.54f),
        NormalizedPoint(0.25f, 0.66f),
        NormalizedPoint(0.26f, 0.72f),
        NormalizedPoint(0.38f, 0.72f),
        NormalizedPoint(0.50f, 0.72f),
        NormalizedPoint(0.62f, 0.72f),
        NormalizedPoint(0.74f, 0.72f),
      )
    val slowLSamples =
      slowLPoints.map { pt ->
        com.example.model.SpatioTemporalSample(x = pt.x, y = pt.y, velocity = 0.08f)
      }
    assertTrue(
      "Slow deliberate L trajectory must pass DTW non-gesture gate",
      DtwGestureEngine.passesNonGestureGate(slowLSamples),
    )

    val template =
      CustomGestureTemplate(
        id = "custom_l",
        name = "L Shape",
        action = DeviceAction.GLOBAL_HOME,
        points = slowLPoints,
        spatioTemporalSamples = slowLSamples,
        enabled = true,
      )
    val directMatch =
      DtwGestureEngine.matchSpatioTemporalTemplate(
        rawSamples = slowLSamples,
        templates = listOf(template),
        sensitivity = 0.65f,
      )
    assertNotNull("Direct DTW match should succeed on slow L trajectory", directMatch)
    assertEquals("custom_l", directMatch?.template?.id)

    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val customMatched = mutableListOf<String>()
    val settings =
      com.example.model.CalibrationSettings(
        sensitivity = 0.65f,
        dtwSensitivity = 0.70f,
        cooldownMs = 300,
        wakeGestureGuardEnabled = false,
        enableMediaPipeEngine = false,
        enablePoseEngine = false,
        enableFaceEngine = false,
        enableOpticalEngine = false,
        enableYuvSegmentation = false,
        enableTemporalClassifier = false,
      )
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { settings },
        customTemplatesProvider = { listOf(template) },
        onTelemetry = {},
        onGestureDetected = {},
        onCustomGestureDetected = { tpl, _ -> customMatched.add(tpl.id) },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )
    try {
      val basePts = List(21) { NormalizedPoint(0.25f, 0.20f) }
      val pts3d = List(21) { com.example.vision.Landmark3D(0.25f, 0.20f, 0f) }
      var t = 1000L
      for (pt in slowLPoints) {
        t += 90L
        val out =
          com.example.vision.MediaPipeFrameOutput(
            analysis =
              com.example.vision.HandPoseAnalysis(
                points21 = basePts,
                landmarks3d = pts3d,
                worldLandmarks3d = pts3d,
                bounds = com.example.model.NormalizedRect(0.15f, 0.15f, 0.5f, 0.5f),
                primaryIndexTip = pt,
                pinchRatio = 0.8f,
                isPinched = false,
                fingerCount = 4,
                staticPose = null,
                staticPoseLabel = null,
                wristAngleRad = 0f,
                wristAngleDeg = 0f,
                avgZ = 0f,
                palmSpan = 0.2f,
              ),
            secondaryHandPoints = emptyList(),
            handsDetectedCount = 1,
            primaryHandSide = "Der.",
            stableStaticGesture = null,
            airPushDetected = false,
            bimanualGesture = null,
          )
        analyzer.handleMediaPipeOutputForTest(out, settings, nowMs = t)
      }
      // Pause motion for >190ms at final point to trigger curved DTW evaluation
      t += 260L
      val finalPt = slowLPoints.last()
      analyzer.handleMediaPipeOutputForTest(
        com.example.vision.MediaPipeFrameOutput(
          analysis =
            com.example.vision.HandPoseAnalysis(
              points21 = basePts,
              landmarks3d = pts3d,
              worldLandmarks3d = pts3d,
              bounds = com.example.model.NormalizedRect(0.15f, 0.15f, 0.5f, 0.5f),
              primaryIndexTip = finalPt,
              pinchRatio = 0.8f,
              isPinched = false,
              fingerCount = 4,
              staticPose = null,
              staticPoseLabel = null,
              wristAngleRad = 0f,
              wristAngleDeg = 0f,
              avgZ = 0f,
              palmSpan = 0.2f,
            ),
          secondaryHandPoints = emptyList(),
          handsDetectedCount = 1,
          primaryHandSide = "Der.",
          stableStaticGesture = null,
          airPushDetected = false,
          bimanualGesture = null,
        ),
        settings,
        nowMs = t,
      )
      assertEquals(listOf("custom_l"), customMatched)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `hybrid analyzer reclaims stalled in-flight frames beyond hard abandon timeout`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val telemetryCount = java.util.concurrent.atomic.AtomicInteger(0)
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = {
          com.example.model.CalibrationSettings(
            enableMediaPipeEngine = false,
            enablePoseEngine = false,
            enableFaceEngine = false,
            enableOpticalEngine = false,
            enableYuvSegmentation = false,
          )
        },
        customTemplatesProvider = { emptyList() },
        onTelemetry = { telemetryCount.incrementAndGet() },
        onGestureDetected = {},
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )
    val dummyProxy =
      object : ImageProxy {
        override fun close() = Unit
        override fun getCropRect() = android.graphics.Rect()
        override fun setCropRect(rect: android.graphics.Rect?) = Unit
        override fun getFormat(): Int = 1
        override fun getHeight(): Int = 480
        override fun getWidth(): Int = 640
        override fun getPlanes(): Array<ImageProxy.PlaneProxy> = emptyArray()
        override fun getImageInfo(): ImageInfo =
          object : ImageInfo {
            override fun getTagBundle() = androidx.camera.core.impl.TagBundle.emptyBundle()
            override fun getTimestamp(): Long = 100L
            override fun getRotationDegrees(): Int = 0
            override fun populateExifData(exifBuilder: androidx.camera.core.impl.utils.ExifData.Builder) = Unit
          }

        @androidx.camera.core.ExperimentalGetImage
        override fun getImage(): android.media.Image? = null
        override fun toBitmap(): android.graphics.Bitmap =
          android.graphics.Bitmap.createBitmap(640, 480, android.graphics.Bitmap.Config.ARGB_8888)
      }

    try {
      org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(6000))
      val nowMs = android.os.SystemClock.elapsedRealtime()
      repeat(3) { analyzer.injectStalledInFlightFrameForTest(nowMs - 5000L) }
      assertEquals(3, analyzer.inFlightFrameCountForTest())

      analyzer.analyze(dummyProxy)
      assertEquals("Stalled leases past 4500ms must be reclaimed", 0, analyzer.inFlightFrameCountForTest())
      assertTrue("Pipeline must recover and emit telemetry", telemetryCount.get() > 0)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `hybrid analyzer wake guard unlocks with palm hold even when palm hold toggles soft pause`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    var wakeUnlockedCount = 0
    val detectedGestures = mutableListOf<GestureType>()
    val telemetryList = mutableListOf<com.example.model.DetectorTelemetry>()
    val settings =
      com.example.model.CalibrationSettings(
        wakeGestureGuardEnabled = true,
        holdDurationMs = 350,
        cooldownMs = 400,
        enableMediaPipeEngine = false,
        enablePoseEngine = false,
        enableFaceEngine = false,
        enableOpticalEngine = false,
        enableYuvSegmentation = false,
        enableTemporalClassifier = false,
      )
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { settings },
        customTemplatesProvider = { emptyList() },
        actionForGestureProvider = { g ->
          if (g == GestureType.PALM_HOLD) DeviceAction.TOGGLE_DETECTOR_PAUSE else DeviceAction.GLOBAL_HOME
        },
        onTelemetry = { telemetryList.add(it) },
        onGestureDetected = { detectedGestures.add(it.gesture) },
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
        onWakeUnlocked = { wakeUnlockedCount++ },
      )

    try {
      val pts = List(21) { NormalizedPoint(0.5f, 0.45f) }
      val pts3d = List(21) { com.example.vision.Landmark3D(0.5f, 0.45f, 0f) }
      val out =
        com.example.vision.MediaPipeFrameOutput(
          analysis =
            com.example.vision.HandPoseAnalysis(
              points21 = pts,
              landmarks3d = pts3d,
              worldLandmarks3d = pts3d,
              bounds = com.example.model.NormalizedRect(0.3f, 0.3f, 0.7f, 0.7f),
              primaryIndexTip = NormalizedPoint(0.5f, 0.45f),
              pinchRatio = 0.8f,
              isPinched = false,
              fingerCount = 5,
              staticPose = null,
              staticPoseLabel = null,
              wristAngleRad = 0f,
              wristAngleDeg = 0f,
              avgZ = 0f,
              palmSpan = 0.2f,
            ),
          secondaryHandPoints = emptyList(),
          handsDetectedCount = 1,
          primaryHandSide = "Der.",
          stableStaticGesture = null,
          airPushDetected = false,
          bimanualGesture = null,
        )

      val t0 = android.os.SystemClock.elapsedRealtime() + 2000L
      // Hold palm steady beyond holdDurationMs (350ms) while Wake Guard is locked
      analyzer.handleMediaPipeOutputForTest(out, settings, nowMs = t0)
      analyzer.handleMediaPipeOutputForTest(out, settings, nowMs = t0 + 200L)
      analyzer.handleMediaPipeOutputForTest(out, settings, nowMs = t0 + 420L)

      assertEquals("PALM_HOLD must unlock Wake Guard instead of staying locked", 1, wakeUnlockedCount)
      assertTrue(
        "Unlocking Wake Guard must not immediately fire TOGGLE_DETECTOR_PAUSE on same hold",
        detectedGestures.isEmpty(),
      )

      // Soft pausing and unpausing must refresh wake window
      analyzer.setUserSoftPaused(true)
      analyzer.setUserSoftPaused(false)
      assertFalse(
        "Unpausing must refresh Wake Guard active window",
        telemetryList.last().isWakeLocked,
      )
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `accessibility service ignores stale drag cancel after starting a new drag session`() {
    val controller = Robolectric.buildService(GestureControlAccessibilityService::class.java)
    val service = controller.create().get()
    service.onServiceConnectedForTest()
    val cancelled = AtomicBoolean(false)
    GestureControlAccessibilityService.onDragCancelledListener = { cancelled.set(true) }
    try {
      service.startPointerDrag(0.3f, 0.3f)
      ShadowLooper.idleMainLooper()
      assertEquals(1, shadowOf(service).gesturesDispatched.size)
      val firstDispatch = shadowOf(service).gesturesDispatched[0]
      val callbackField =
        firstDispatch.javaClass.getDeclaredField("callback").apply { isAccessible = true }
      val descField =
        firstDispatch.javaClass.getDeclaredField("description").apply { isAccessible = true }
      val firstCallback =
        callbackField.get(firstDispatch) as? android.accessibilityservice.AccessibilityService.GestureResultCallback
      val firstDescription =
        descField.get(firstDispatch) as? android.accessibilityservice.GestureDescription
      assertNotNull(firstCallback)

      // Start a brand-new drag session (superseding the first session ID)
      service.startPointerDrag(0.6f, 0.6f)
      ShadowLooper.idleMainLooper()
      assertEquals(2, shadowOf(service).gesturesDispatched.size)
      assertTrue(service.isDragSessionActiveForTest())

      // Late cancellation from the superseded first stroke must NOT cancel the new drag session
      firstCallback?.onCancelled(firstDescription)
      ShadowLooper.idleMainLooper()
      assertFalse(
        "Stale stroke onCancelled must not fire drag cancellation listener",
        cancelled.get(),
      )
      assertTrue(
        "New drag session must remain active after stale cancellation callback",
        service.isDragSessionActiveForTest(),
      )
    } finally {
      GestureControlAccessibilityService.onDragCancelledListener = null
      service.onUnbind(null)
      controller.destroy()
    }
  }

  @Test
  fun `device action executor keeps in-app brightness null after clear despite prior calls`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    try {
      DeviceActionExecutor.applyContinuousBrightness(context, 0.72f)
      assertEquals(0.72f, DeviceActionExecutor.inAppBrightness.value!!, 0.001f)
      DeviceActionExecutor.clearInAppBrightness(context)
      assertNull(DeviceActionExecutor.inAppBrightness.value)
      val prefs = context.getSharedPreferences("gestocam_brightness_backup", Context.MODE_PRIVATE)
      assertFalse(prefs.contains("saved_brightness_mode"))
      assertFalse(prefs.contains("saved_brightness_byte"))
    } finally {
      DeviceActionExecutor.clearInAppBrightness(context)
    }
  }

  @Test
  fun `kalman filter peekPredict does not mutate state across repeated pre-observation queries`() {
    val tracker = com.example.vision.KalmanRoiTracker()
    val rect1 = com.example.model.NormalizedRect(0.2f, 0.2f, 0.4f, 0.4f)
    val rect2 = com.example.model.NormalizedRect(0.3f, 0.25f, 0.5f, 0.45f)
    tracker.observeHandBounds(rect1, nowMs = 1000L, isHighConfidence = true)
    tracker.observeHandBounds(rect2, nowMs = 1100L, isHighConfidence = true)

    val firstPeek = tracker.predictNextRoi(nowMs = 1150L)
    val secondPeek = tracker.predictNextRoi(nowMs = 1150L)
    assertNotNull(firstPeek)
    assertNotNull(secondPeek)
    assertEquals(firstPeek!!.left, secondPeek!!.left, 0.0001f)
    assertEquals(firstPeek.top, secondPeek.top, 0.0001f)
    assertEquals(firstPeek.right, secondPeek.right, 0.0001f)
    assertEquals(firstPeek.bottom, secondPeek.bottom, 0.0001f)
  }

  @Test
  fun `camera availability monitor and coordinator session state track pending open and error transitions`() {
    val pendingDelay =
      com.example.service.CameraAvailabilityMonitor.recoveryDelayForState(
        androidx.camera.core.CameraState.Type.PENDING_OPEN
      )
    val closingDelay =
      com.example.service.CameraAvailabilityMonitor.recoveryDelayForState(
        androidx.camera.core.CameraState.Type.CLOSING
      )
    assertTrue("PENDING_OPEN fallback delay must exceed 2000ms", pendingDelay >= 2200L)
    assertTrue("PENDING_OPEN fallback delay should exceed CLOSING delay", pendingDelay > closingDelay)

    DetectorCoordinator.reportCameraError("Test camera fault")
    assertTrue(
      DetectorCoordinator.sessionState.value is com.example.service.DetectorSessionState.Error
    )
    DetectorCoordinator.reportCameraError(null)
    assertTrue(
      DetectorCoordinator.sessionState.value is com.example.service.DetectorSessionState.Idle
    )
  }

  @Test
  fun `accessibility service normal endPointerDrag does not invoke drag cancellation listener`() {
    val controller = Robolectric.buildService(GestureControlAccessibilityService::class.java)
    val service = controller.create().get()
    service.onServiceConnectedForTest()
    val cancelled = AtomicBoolean(false)
    GestureControlAccessibilityService.onDragCancelledListener = { cancelled.set(true) }
    try {
      service.startPointerDrag(0.4f, 0.4f)
      ShadowLooper.idleMainLooper()
      assertTrue(service.isDragSessionActiveForTest())

      service.endPointerDrag(0.55f, 0.55f)
      ShadowLooper.idleMainLooper()
      // Initial stroke is still in-flight, so session waits for onCompleted -> finishDragStroke
      assertTrue(service.isDragSessionActiveForTest())

      // Complete initial stroke; pendingDragEnd triggers finishDragStroke -> final lift stroke
      val firstDispatch = shadowOf(service).gesturesDispatched[0]
      val callbackField =
        firstDispatch.javaClass.getDeclaredField("callback").apply { isAccessible = true }
      val descField =
        firstDispatch.javaClass.getDeclaredField("description").apply { isAccessible = true }
      val firstCallback =
        callbackField.get(firstDispatch) as? android.accessibilityservice.AccessibilityService.GestureResultCallback
      val firstDescription =
        descField.get(firstDispatch) as? android.accessibilityservice.GestureDescription
      firstCallback?.onCompleted(firstDescription)
      ShadowLooper.idleMainLooper()

      assertFalse(service.isDragSessionActiveForTest())
      assertEquals(2, shadowOf(service).gesturesDispatched.size)
      assertFalse(
        "Normal endPointerDrag termination must not fire onDragCancelledListener",
        cancelled.get(),
      )
    } finally {
      GestureControlAccessibilityService.onDragCancelledListener = null
      service.onUnbind(null)
      controller.destroy()
    }
  }

  @Test
  fun `hybrid analyzer static gesture cooldown does not suppress palm hold progression`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val detected = mutableListOf<GestureType>()
    val settings =
      com.example.model.CalibrationSettings(
        cooldownMs = 800,
        holdDurationMs = 350,
        wakeGestureGuardEnabled = false,
        enableMediaPipeEngine = false,
        enablePoseEngine = false,
        enableFaceEngine = false,
        enableOpticalEngine = false,
        enableYuvSegmentation = false,
        enableTemporalClassifier = false,
      )
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { settings },
        customTemplatesProvider = { emptyList() },
        actionForGestureProvider = { g ->
          when (g) {
            GestureType.FIST_GRAB -> DeviceAction.MEDIA_PLAY_PAUSE
            GestureType.PALM_HOLD -> DeviceAction.GLOBAL_HOME
            else -> DeviceAction.NONE
          }
        },
        onTelemetry = {},
        onGestureDetected = { detected.add(it.gesture) },
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )

    try {
      val pts = List(21) { NormalizedPoint(0.5f, 0.5f) }
      val pts3d = List(21) { com.example.vision.Landmark3D(0.5f, 0.5f, 0f) }
      fun mpOut(staticGesture: GestureType?, fingerCount: Int) =
        com.example.vision.MediaPipeFrameOutput(
          analysis =
            com.example.vision.HandPoseAnalysis(
              points21 = pts,
              landmarks3d = pts3d,
              worldLandmarks3d = pts3d,
              bounds = com.example.model.NormalizedRect(0.3f, 0.3f, 0.7f, 0.7f),
              primaryIndexTip = NormalizedPoint(0.5f, 0.5f),
              pinchRatio = 0.8f,
              isPinched = false,
              fingerCount = fingerCount,
              staticPose = staticGesture,
              staticPoseLabel = null,
              wristAngleRad = 0f,
              wristAngleDeg = 0f,
              avgZ = 0f,
              palmSpan = 0.2f,
            ),
          secondaryHandPoints = emptyList(),
          handsDetectedCount = 1,
          primaryHandSide = "Der.",
          stableStaticGesture = staticGesture,
          airPushDetected = false,
          bimanualGesture = null,
        )

      val t0 = 10_000L
      // Trigger FIST_GRAB at t0
      analyzer.handleMediaPipeOutputForTest(mpOut(GestureType.FIST_GRAB, 4), settings, nowMs = t0)
      assertEquals(listOf(GestureType.FIST_GRAB), detected)

      // Within FIST_GRAB cooldown window, FSM must still progress PALM_HOLD without getting suppressed
      analyzer.handleMediaPipeOutputForTest(mpOut(GestureType.FIST_GRAB, 5), settings, nowMs = t0 + 150L)
      analyzer.handleMediaPipeOutputForTest(mpOut(GestureType.FIST_GRAB, 5), settings, nowMs = t0 + 380L)
      val midSnap = analyzer.telemetrySnapshotForTest(settings, nowMs = t0 + 380L)
      assertTrue(
        "Cooldown on static gesture must not block kinematicsFsm holdProgress",
        midSnap.holdProgress > 0.4f,
      )

      // Once global cooldown elapses, holding steady completes PALM_HOLD
      analyzer.handleMediaPipeOutputForTest(mpOut(null, 5), settings, nowMs = t0 + 860L)
      assertTrue(
        "PALM_HOLD should emit after cooldown rather than having been stalled/reset",
        detected.contains(GestureType.PALM_HOLD),
      )
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `pointer drag continues across pinch dead-band and clears stale holdProgress`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    val fusion = SensorFusionMonitor(context)
    val dragStarts = mutableListOf<NormalizedPoint>()
    val dragMoves = mutableListOf<NormalizedPoint>()
    val dragEnds = mutableListOf<NormalizedPoint>()
    var currentSettings =
      com.example.model.CalibrationSettings(
        pointerMode = com.example.model.PointerMode.OFF,
        holdDurationMs = 500,
        wakeGestureGuardEnabled = false,
        enableMediaPipeEngine = false,
        enablePoseEngine = false,
        enableFaceEngine = false,
        enableOpticalEngine = false,
        enableYuvSegmentation = false,
        enableTemporalClassifier = false,
      )
    val analyzer =
      HybridGestureAnalyzer(
        context = context,
        sensorFusion = fusion,
        lowLightController = LowLightController(),
        settingsProvider = { currentSettings },
        customTemplatesProvider = { emptyList() },
        actionForGestureProvider = { DeviceAction.GLOBAL_HOME },
        onTelemetry = {},
        onGestureDetected = {},
        onCustomGestureDetected = { _, _ -> },
        onAnalogLevelChanged = { _, _ -> },
        onPointerTap = { _, _ -> },
        onPointerDragStart = { pt, _ -> dragStarts.add(pt) },
        onPointerDragMove = { pt, _ -> dragMoves.add(pt) },
        onPointerDragEnd = { pt, _ -> dragEnds.add(pt) },
        onLuminanceSampled = {},
        onRecordingPointsUpdated = { _, _ -> },
      )

    try {
      fun frame(x: Float, y: Float, pinchRatio: Float, isPinched: Boolean): com.example.vision.MediaPipeFrameOutput {
        val pts = List(21) { NormalizedPoint(x, y) }
        val pts3d = List(21) { com.example.vision.Landmark3D(x, y, 0f) }
        return com.example.vision.MediaPipeFrameOutput(
          analysis =
            com.example.vision.HandPoseAnalysis(
              points21 = pts,
              landmarks3d = pts3d,
              worldLandmarks3d = pts3d,
              bounds = com.example.model.NormalizedRect(0.2f, 0.2f, 0.8f, 0.8f),
              primaryIndexTip = NormalizedPoint(x, y),
              pinchRatio = pinchRatio,
              isPinched = isPinched,
              fingerCount = 5,
              staticPose = null,
              staticPoseLabel = null,
              wristAngleRad = 0f,
              wristAngleDeg = 0f,
              avgZ = 0f,
              palmSpan = 0.2f,
            ),
          secondaryHandPoints = emptyList(),
          handsDetectedCount = 1,
          primaryHandSide = "Der.",
          stableStaticGesture = null,
          airPushDetected = false,
          bimanualGesture = null,
        )
      }

      // Build partial hold progress while PointerMode.OFF
      analyzer.handleMediaPipeOutputForTest(frame(0.5f, 0.45f, 0.8f, false), currentSettings, nowMs = 2000L)
      analyzer.handleMediaPipeOutputForTest(frame(0.5f, 0.45f, 0.8f, false), currentSettings, nowMs = 2250L)
      assertTrue(analyzer.telemetrySnapshotForTest(currentSettings, 2250L).holdProgress > 0.2f)

      // Switch to HAND_POINTER -> holdProgress resets to 0 and open pinch arms state
      currentSettings = currentSettings.copy(pointerMode = com.example.model.PointerMode.HAND_POINTER)
      analyzer.handleMediaPipeOutputForTest(frame(0.5f, 0.45f, 0.8f, false), currentSettings, nowMs = 2300L)
      assertEquals(0f, analyzer.telemetrySnapshotForTest(currentSettings, 2300L).holdProgress, 0.001f)

      // Close pinch > 360ms to start drag
      analyzer.handleMediaPipeOutputForTest(frame(0.5f, 0.45f, 0.24f, true), currentSettings, nowMs = 2350L)
      analyzer.handleMediaPipeOutputForTest(frame(0.52f, 0.45f, 0.24f, true), currentSettings, nowMs = 2750L)
      assertEquals(1, dragStarts.size)

      // Move inside hysteresis dead-band (pinchRatio = 0.42f, isPinched = false, <= 0.50f)
      analyzer.handleMediaPipeOutputForTest(frame(0.62f, 0.48f, 0.42f, false), currentSettings, nowMs = 2820L)
      assertEquals("Drag moves must continue through pinch hysteresis dead-band", 1, dragMoves.size)
      assertTrue(analyzer.telemetrySnapshotForTest(currentSettings, 2820L).isPointerDragging)

      // Open pinch (> 0.50f) ends drag cleanly
      analyzer.handleMediaPipeOutputForTest(frame(0.65f, 0.48f, 0.82f, false), currentSettings, nowMs = 2890L)
      assertEquals(1, dragEnds.size)
      assertFalse(analyzer.telemetrySnapshotForTest(currentSettings, 2890L).isPointerDragging)
    } finally {
      analyzer.close()
    }
  }

  @Test
  fun `detector coordinator schedules bounded transient retry on initial bind failure`() {
    val context = ApplicationProvider.getApplicationContext<Context>()
    shadowOf(context.applicationContext as android.app.Application)
      .grantPermissions(android.Manifest.permission.CAMERA)
    val coordinator = DetectorCoordinator
    coordinator.setBackgroundServiceRunning(false)
    coordinator.setUserStoppedDetector(false)

    val lifecycleRegistryOwner =
      object : androidx.lifecycle.LifecycleOwner {
        val registry = androidx.lifecycle.LifecycleRegistry(this).apply {
          currentState = androidx.lifecycle.Lifecycle.State.STARTED
        }
        override val lifecycle: androidx.lifecycle.Lifecycle
          get() = registry
      }

    try {
      // First initial transient bind failure schedules 1 recovery retry instead of failing hard
      coordinator.handleBindFailureForTest(
        context = context,
        lifecycleOwner = lifecycleRegistryOwner,
        error = IllegalStateException("Camera HAL releasing previous client"),
        isRecovery = false,
        wasYielded = false,
      )
      assertTrue(coordinator.isCameraYielded.value)
      assertTrue(coordinator.hasPendingCameraRecoveryForTest())

      // Second consecutive initial failure exhausts initial retry budget and reports Error
      coordinator.handleBindFailureForTest(
        context = context,
        lifecycleOwner = lifecycleRegistryOwner,
        error = IllegalStateException("Camera HAL unavailable"),
        isRecovery = false,
        wasYielded = false,
      )
      assertFalse(coordinator.isCameraYielded.value)
      assertFalse(coordinator.hasPendingCameraRecoveryForTest())
      assertNotNull(coordinator.cameraError.value)
    } finally {
      coordinator.setUserStoppedDetector(true)
      coordinator.unbindCamera(context)
      coordinator.reportCameraError(null)
    }
  }
}
