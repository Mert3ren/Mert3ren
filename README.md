# Mert Eren Yanık

**Embedded systems · Robotics · Computer vision**  
Istanbul, Türkiye &nbsp; · &nbsp; [LinkedIn](https://www.linkedin.com/in/mert-eren-yan%C4%B1k-42ba6631b/) &nbsp; · &nbsp; [Medium](https://medium.com/@merterenyaniks)

I build onboard vision software for UAVs and measure how fast models run on different hardware. I’m a third-year Computer Engineering student at Düzce University (2028, GPA 3.25/4.00).

**Open to summer 2027 internships and a long-term engineering placement in 2027–28.**

## Embedded systems and robotics

### Autonomous flight and onboard vision
**TEKNOFEST Fighting UAV Competition · Team captain and finalist**

- Deployed and optimized YOLO inference on an **NVIDIA Jetson Orin NX** running Linux. Integrated the onboard software with a Pixhawk Cube Orange using ROS 2 and MAVLink.
- Helped build the aircraft model and the Gazebo simulation world. Tested autonomous flight software with ArduPilot software-in-the-loop and Mission Planner.
- Prepared a dataset of **17,500+ annotated images** with Roboflow and trained and evaluated YOLO models, including YOLO11m.

[From simulation to embedded vision with YOLO, Gazebo and ROS 2 ↗](https://medium.com/p/c3cd571e5c13) · *Medium, in Turkish*

### [Edgebench · Measuring inference latency](https://github.com/Mert3ren/Mert3ren/tree/main/projects/edge-ai-benchmark)
**Python · ONNX Runtime · YOLO11n**

At 30 FPS, each frame has a **33.33 ms** deadline. I timed 100 inference calls per input size on a cloud CPU. At 320 × 320, the model averaged 57.33 FPS but one call took 41.72 ms. At 640 × 640, all 100 calls missed the deadline.

[Experiment](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/docs/frame-budget.md) · [Python code](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/edgebench/core.py) · [200 measurements](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/docs/example/samples.csv) · [Dashboard](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/docs/report.png)

## Competition projects

### GlioVision · GBM-AID
**TEKNOFEST 2026 Oncology 3T · Best AI-Focused Project Award · 6th place**

Our five-person team built a research prototype for glioblastoma decision support. I worked on MRI preprocessing, model training and the software architecture that brought imaging, clinical and molecular data together.

### [Mars Space Vision](https://github.com/Mert3ren/Mars-Space-Vision)
**NASA Space Apps Challenge 2026 · Istanbul · Galactic Problem Solver**

I contributed to a simulator that plans astronaut walks across Gale Crater. It uses USGS elevation data and A* search to plan the outward and return routes separately. In the demo, a 40-minute delay turns a **24-minute safety margin** into a **16-minute shortfall** against the battery reserve.

[Run locally](https://github.com/Mert3ren/Mars-Space-Vision#run-locally) · [Routing code](https://github.com/Mert3ren/Mars-Space-Vision/blob/main/src/mission.ts) · [Scenario test](https://github.com/Mert3ren/Mars-Space-Vision/blob/main/tests/gale-demo.test.mjs) · [Medium article in Turkish](https://medium.com/p/b2ac6dcdc8f4)

[![Three routes across Gale Crater. The direct round trip takes 46 minutes including a 15-minute science stop.](https://raw.githubusercontent.com/Mert3ren/Mars-Space-Vision/main/docs/gale-routes.svg)](https://github.com/Mert3ren/Mars-Space-Vision#try-a-40-minute-delay)

## Tools I work with

| Area | Technologies |
| --- | --- |
| Programming | Python, C, C++, C#, TypeScript, SQL |
| Embedded hardware | Jetson Orin NX, Pixhawk Cube Orange, ESP32, Raspberry Pi, Arduino |
| Robotics and simulation | ROS 2, MAVLink, ArduPilot, Gazebo, Mission Planner |
| Vision and inference | OpenCV, YOLO, PyTorch, TensorFlow, CUDA, TensorRT, NumPy, Roboflow |
| Software and tooling | Linux, Git, Docker, FastAPI, React, Leaflet |

**Currently studying** modern C++, real-time systems and reproducible edge AI benchmarks.  
**Training** · BTK Academy certificates in Python, OpenCV and image processing.  
**Languages** · Turkish (native) and English (B2).
