# Mert Eren Yanık

**Embedded systems · Robotics · Computer vision**  
Istanbul, Türkiye &nbsp; · &nbsp; [LinkedIn](https://www.linkedin.com/in/mert-eren-yan%C4%B1k-42ba6631b/) &nbsp; · &nbsp; [Featured project](https://github.com/Mert3ren/Mars-Space-Vision)

I build software for robots and train vision models that run on embedded hardware. My work ranges from deploying YOLO on an NVIDIA Jetson Orin NX to planning simulated astronaut walks on Mars.

I’m a third-year Computer Engineering student at Düzce University, graduating in 2028 (GPA 3.25/4.00). **I’m looking for summer 2027 internships and a long-term engineering placement in 2027–28.**

## Engineering projects

### Autonomous flight and onboard vision
**TEKNOFEST Fighting UAV Competition · Team captain and finalist**

- Prepared a dataset of **17,500+ annotated images** with Roboflow and trained and evaluated YOLO models, including YOLO11m.
- Deployed and optimized inference on **Jetson Orin NX** under Linux. Integrated onboard software with a Pixhawk Cube Orange flight controller using ROS 2 and MAVLink.
- Helped build the aircraft model and Gazebo world for flight simulation. Tested autonomous flight software with ArduPilot software-in-the-loop and Mission Planner.

### [Edgebench · Edge AI Performance Benchmark](https://github.com/Mert3ren/Mert3ren/tree/main/projects/edge-ai-benchmark)
**Python · ONNX Runtime · YOLO11n**

Can a model that averages **57.33 FPS** still miss a 30 FPS deadline? I measured 100 calls at each of two input sizes on a cloud CPU. At 320 × 320, one call took 41.72 ms. At 640 × 640, every call exceeded 33.33 ms.

[Read the experiment](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/docs/frame-budget.md) &nbsp; · &nbsp; [Inspect the Python code](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/edgebench/core.py) &nbsp; · &nbsp; [View the dashboard](https://github.com/Mert3ren/Mert3ren/blob/main/projects/edge-ai-benchmark/docs/report.png)

### [Mars Space Vision](https://github.com/Mert3ren/Mars-Space-Vision)
**NASA Space Apps Challenge 2026 · Istanbul · Galactic Problem Solver**

How long can an astronaut stay at a science stop and still get back with enough battery and oxygen? I built an offline planner to explore that trade-off on real Martian terrain.

[![Three routes across Gale Crater. The direct round trip takes 46 minutes including a 15-minute science stop.](https://raw.githubusercontent.com/Mert3ren/Mars-Space-Vision/main/docs/gale-routes.svg)](https://github.com/Mert3ren/Mars-Space-Vision#try-a-40-minute-delay)

I processed USGS elevation data in Python and used A* search to compare routes in TypeScript. The simulator calculates the return leg separately because a slope can take longer to climb than to descend.

[Run the demo](https://github.com/Mert3ren/Mars-Space-Vision#run-locally) &nbsp; · &nbsp; [Read the routing code](https://github.com/Mert3ren/Mars-Space-Vision/blob/main/src/mission.ts) &nbsp; · &nbsp; [See the delay test](https://github.com/Mert3ren/Mars-Space-Vision/blob/main/tests/gale-demo.test.mjs)

### GlioVision · GBM-AID
**TEKNOFEST 2026 Oncology 3T · Best AI-Focused Project Award · 6th place**

Our five-person team built a research prototype for glioblastoma decision support. I worked on MRI preprocessing, training models and designing the software architecture that brought imaging, clinical and molecular data together.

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
