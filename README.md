# Igenai Unified L40S RunPod Serverless Worker

Єдиний RunPod Serverless GPU воркер на **NVIDIA L40S (48 GB VRAM)** для всіх трьох наших задач:
1. **`v2_scene`** — `DA3METRIC-LARGE` + `GeoCalib` + `SAM 2.1` + `KeypointRCNN` + `fit_fixed` (`/opt/venv-v2`)
2. **`sharp`** — Apple `ML-SHARP` (1 фото → 3D Gaussian Splat `.ply`) (`/opt/venv-sharp`)
3. **`difix`** — NVIDIA `Difix3D+` (`nvidia/difix_ref`, 1-крокове очищення рендерів за референсом) (`/opt/venv-sharp`)

Обидва середовища шарять базовий PyTorch 2.6 + CUDA 12.4 (`--system-site-packages`) без дублювання ваг, а моделі кешуються на RunPod Network Volume (`/runpod-volume`).

## Команди керування

```powershell
# Деплой Network Volume (30 GB) + L40S Serverless Endpoint
python scripts/runpod_deploy.py deploy

# Статус ендпоінта, воркерів і балансу
python scripts/runpod_deploy.py status

# Запуск повного L40S бенчмарку всіх 3 задач
python scripts/run_benchmark.py

# Видалення ендпоінта і Network Volume (0$ витрат)
python scripts/runpod_deploy.py cleanup
```
