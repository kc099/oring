# GeoCheck - RoboViz CAM1/CAM2 geometry on image folders

Runs RoboViz's own geometry code (YOLO contour = `Cam1GeoMethod` "yolo", `OringMeasurement.MeasureCam2`, the frame-edge
check, `ThresholdConfig.Evaluate` with the `Assets\model{1,2}_{3001,3002}_measurements_stats.csv` limits) exactly as
`InspectionService.RunGeoEvaluation` does, and writes every metric plus the verdict for the image's own model AND for the
other model. Use it to check or re-derive the geometry limits.

```
dotnet build GeoCheck.csproj -c Release -o <out dir>        (references J:\...\RoboViz\RoboViz.csproj)
<out dir>\GeoCheck.exe --assets J:\optimatzed_se\inspection-feature-hardware-trigger\RoboViz\Assets --out results.csv ^
    "M1|CAM1|good|E:\StandardElastomersData\Model_1\good\CAM1" "M2|CAM2|bad|E:\StandardElastomersData\Model_2\bad\CAM2" ...
```
Build to a separate `-o` folder so the RoboViz bin\ folders are not touched.

`geo_results_2026-12-03.csv`: all CAM1/CAM2 images of E:\StandardElastomersData + the whole 12-01 session on G:
(class `bad_1201_all`). Result: with the right model selected every good image passes (inner-radius margin 3-4 px);
with the other model selected every good Model 1 image is REWORK "Inner Radius".
