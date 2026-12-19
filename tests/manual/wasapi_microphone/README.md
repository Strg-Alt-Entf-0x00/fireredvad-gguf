# FireRedVAD WASAPI microphone manual test

This Windows/MSVC-only manual test captures from the default microphone and
sends mono 16 kHz audio to FireRedVAD in 200 ms windows. It checks the
negotiated capture format and reports each speech score. Capture uses a
bounded single-producer/single-consumer ring; inference and console output run
outside the WASAPI callback. If audio packets are dropped, the test stops
rather than scoring across a discontinuity.

Configure and build the optional target:

```powershell
$buildDir = 'path-to-build-directory'
cmake -S . -B $buildDir `
  -G 'Visual Studio 17 2022' -A x64 `
  -Dfireredvad_BUILD_WASAPI_MANUAL_TEST=ON `
  -Dfireredvad_BUILD_EXAMPLES=OFF `
  -Dfireredvad_BUILD_CONVERTER=OFF `
  -DBUILD_TESTING=OFF
cmake --build $buildDir --config Release `
  --target fireredvad-manual-wasapi-microphone
```

Run it with an existing FireRedVAD GGUF model:

```powershell
$model = 'C:\path\to\model.gguf'
$manualTest = Join-Path $buildDir 'tests\manual\Release\fireredvad-manual-wasapi-microphone.exe'
& $manualTest $model
```

The pinned Windows audio dependency is fetched only when the option is
enabled. The manual target is not registered with CTest, installed, or
included in release packages.
The pinned dependency's license terms are recorded in
`THIRD_PARTY_NOTICES.md`; verify the resolved revision and license before
redistributing a product that bundles it.
