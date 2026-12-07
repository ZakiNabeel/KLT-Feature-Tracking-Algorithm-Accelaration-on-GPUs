# KLT Feature Tracker: GPU Acceleration

High-performance computing course project (FAST-NUCES). It takes the Kanade-Lucas-Tomasi (KLT) feature tracking pipeline from a serial CPU version to massively parallel GPU code, and compares the approaches.

## Results
- **6.22x speedup on 4K input** with the CUDA implementation over the serial baseline.

## What is in this repo
| Folder | What it contains |
|---|---|
| `klt Naive Implementation/` | Serial CPU baseline |
| `klt Open ACC/` | Directive-based GPU port with OpenACC |
| `klt Cuda Implementaion/` | Hand-written CUDA version |
| `DEL2_Report_*.pdf` | Written report with methodology and measurements |
| `Presentation.pdf` | Slides summarising the project |

## CUDA optimisations
- Shared-memory tiling to cut global-memory traffic
- Shared-memory layout that avoids bank conflicts
- On-device bitonic sort, replacing the CPU QuickSort, overlapped using asynchronous CUDA streams

## Tech stack
CUDA C, OpenACC, C, Parallel Computing

## Notes
Group project. See the report for the full breakdown of who did what.
