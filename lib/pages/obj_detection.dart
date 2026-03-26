/*

import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:flutter/services.dart' show rootBundle;

class Yolo11DetectionPage extends StatefulWidget {
  const Yolo11DetectionPage({super.key});

  @override
  State<Yolo11DetectionPage> createState() => _Yolo11DetectionPageState();
}

class _Yolo11DetectionPageState extends State<Yolo11DetectionPage> {
  late CameraController _cameraController;
  late Interpreter _interpreter;

  bool _isModelLoaded = false;
  bool _isDetecting = false;

  List<String> _labels = [];
  List<Map<String, dynamic>> _detections = [];

  double _fps = 0;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    await _loadLabels();
    await _initCamera();
    await _loadModel();
  }

  Future<void> _loadLabels() async {
    final data = await rootBundle.loadString("assets/models/labels.txt");
    _labels = data.split("\n");
  }

  Future<void> _initCamera() async {
    final cameras = await availableCameras();
    final cam = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
    );

    _cameraController = CameraController(
      cam,
      ResolutionPreset.medium,
      enableAudio: false,
    );

    await _cameraController.initialize();
    await _cameraController.startImageStream(_processImage);

    setState(() {});
  }

  Future<void> _loadModel() async {
    _interpreter = await Interpreter.fromAsset(
      "models/yolo11n.tflite",
      options: InterpreterOptions()..threads = 2,
    );

    setState(() => _isModelLoaded = true);
  }

  void _processImage(CameraImage image) async {
    if (!_isModelLoaded || _isDetecting) return;

    _isDetecting = true;

    final start = DateTime.now();

    try {
      // YOLO expects 640x640 or 320x320 depending on exported model
      const inputSize = 640;

      final input = _convertToRGBInput(image, inputSize, inputSize);

      // YOLO-11 output format = [1, N, 6]
      var output = List.filled(1 * 8400 * 6, 0.0).reshape([1, 8400, 6]);

      _interpreter.run(input, output);

      List<Map<String, dynamic>> results = [];

      for (var det in output[0]) {
        final score = det[4];
        if (score < 0.40) continue;

        final cx = det[0];
        final cy = det[1];
        final w = det[2];
        final h = det[3];
        final classId = det[5].toInt();

        results.add({
          "class": classId < _labels.length ? _labels[classId] : "Unknown",
          "score": score,
          "left": cx - w / 2,
          "top": cy - h / 2,
          "right": cx + w / 2,
          "bottom": cy + h / 2,
        });
      }

      _fps = 1000 / DateTime.now().difference(start).inMilliseconds;
      setState(() => _detections = results);
    } catch (e) {
      debugPrint("ERROR: $e");
    }

    _isDetecting = false;
  }

  // Convert YUV → RGB → model tensor
  List<List<List<List<double>>>> _convertToRGBInput(
      CameraImage img, int w, int h) {
    final rgb = List.generate(
      1,
      (_) => List.generate(
        h,
        (_) => List.generate(w, (_) => List.filled(3, 0.0)),
      ),
    );

    final width = img.width;
    final height = img.height;

    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final px = (x * width / w).floor();
        final py = (y * height / h).floor();

        final uvRowStride = img.planes[1].bytesPerRow;
        final uvPixelStride = img.planes[1].bytesPerPixel ?? 1;

        final yp = img.planes[0].bytes[py * width + px];
        final uvIndex =
            uvPixelStride * (px ~/ 2) + uvRowStride * (py ~/ 2);
        final up = img.planes[1].bytes[uvIndex];
        final vp = img.planes[2].bytes[uvIndex];

        double r = yp + 1.402 * (vp - 128);
        double g = yp - 0.344136 * (up - 128) - 0.714136 * (vp - 128);
        double b = yp + 1.772 * (up - 128);

        rgb[0][y][x][0] = r.clamp(0, 255) / 255.0;
        rgb[0][y][x][1] = g.clamp(0, 255) / 255.0;
        rgb[0][y][x][2] = b.clamp(0, 255) / 255.0;
      }
    }

    return rgb;
  }

  @override
  void dispose() {
    _cameraController.dispose();
    _interpreter.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_cameraController.value.isInitialized) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    final size = MediaQuery.of(context).size;

    return Scaffold(
      appBar: AppBar(title: const Text("YOLO-11n Detection")),
      body: Stack(
        children: [
          CameraPreview(_cameraController),

          // Bounding Boxes
          ..._detections.map((d) {
            return Positioned(
              left: d["left"] * size.width / 640,
              top: d["top"] * size.height / 640,
              width: (d["right"] - d["left"]) * size.width / 640,
              height: (d["bottom"] - d["top"]) * size.height / 640,
              child: Container(
                decoration: BoxDecoration(
                  border: Border.all(color: Colors.greenAccent, width: 2),
                ),
                child: Text(
                  "${d["class"]} ${(d["score"] * 100).toStringAsFixed(1)}%",
                  style: const TextStyle(
                      backgroundColor: Colors.black54,
                      color: Colors.white,
                      fontSize: 12),
                ),
              ),
            );
          }),

          Positioned(
            right: 10,
            top: 10,
            child: Text(
              "FPS: ${_fps.toStringAsFixed(1)}",
              style: const TextStyle(
                color: Colors.white,
                backgroundColor: Colors.black54,
                fontSize: 16,
              ),
            ),
          )
        ],
      ),
    );
  }
}

*/
