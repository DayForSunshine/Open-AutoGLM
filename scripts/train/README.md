# 用 ms-swift 微调 AutoGLM-Phone-9B

流程：本机转换数据 → 上传到服务器 → 在服务器的容器里训练 LoRA → 合并权重 → 用 vLLM 部署。

下文中的路径都是示例：`/srv/autoglm` 代表服务器上用来存放数据和训练产物的目录，换成你自己的。

## 1. 本机：转换数据

```bash
python scripts/convert_android_control.py \
  --input "./android_control/android_control-*" \
  --splits ./android_control/splits.json --split train \
  --output-dir ./data/android_control_sft \
  --lang cn --format swift --relative-paths \
  --max-episodes 2000          # 先用子集；去掉即全量
```

- `--format swift`：历史轮的回答带 `"loss": false`，只训练当前步。
- `--relative-paths`：jsonl 里写 `images/xxx.png`，数据目录可以挂载到容器内任意位置。
- `--lang` 要与推理时使用的语言一致。

### 1b. 本机：采集真机轨迹（目标 App 的数据）

加 `--record-dir` 运行 agent，每一步的截图、模型看到的文字、模型输出和执行结果都会保存下来；每个任务结束后会问一次是否成功：

```bash
python main.py --base-url http://服务器:8003/v1 --model autoglm-phone-9b \
  --record-dir /media/prince/data6/datasets/recordings
```

批量跑一组固定任务（任务文件每行一个，`#` 开头为注释），跑完打印成功率：

```bash
BASE_URL=http://服务器:8003/v1 MODEL=autoglm-phone-9b scripts/run_tasks.sh \
  /media/prince/data6/datasets/tasks/baseline.txt \
  /media/prince/data6/datasets/recordings/autoglm-phone-9b
```

对比不同模型在同一组任务上的结果：`python scripts/summarize_recordings.py recordings/模型A recordings/模型B`。

每个任务保存在 `recordings/episodes/<时间>_<id>/`（`episode.json` + `images/`）。复查时可直接编辑 `episode.json`：

| 字段 | 作用 |
|---|---|
| `"label": "success"` / `"fail"` | 任务是否成功；只有 success 的任务会整条导出 |
| 步骤里的 `"corrected_action"` | 这一步的正确动作，如 `do(action="Tap", element=[512,830])`；失败的任务修正后，会导出到这一步为止 |
| 步骤里的 `"corrected_thinking"` | 替换这一步的思考文本（可选） |
| 步骤里的 `"exclude": true` | 不把这一步当训练目标 |

导出成训练数据（格式与 AndroidControl 转换结果相同）：

```bash
python scripts/export_trajectories.py \
  --record-dir /media/prince/data6/datasets/recordings \
  --output-dir /media/prince/data6/datasets/traj_sft \
  --format swift --app 美团 --app 高德地图
```

要和 AndroidControl 混合训练，把两份 jsonl 和 `images/` 放进同一个数据目录（导出的图片以 `rec_` 开头，不会重名），训练时用空格分隔多个文件，`#N` 表示从该文件抽取 N 条：

```bash
docker exec -d -e DATASET="trajectories.jsonl android_control_train.jsonl#3000" \
  autoglm-train bash /scripts/swift_sft_lora.sh
```

## 2. 上传到服务器

只需上传转换结果和这两个脚本，不用传原始 TFRecord：

```bash
rsync -avP data/android_control_sft/ 用户@服务器:/srv/autoglm/data/
rsync -avP scripts/train/            用户@服务器:/srv/autoglm/scripts/
```

上传前在服务器上 `df -h /srv/autoglm` 确认空间：除了数据，还要留出 checkpoint 和合并后的模型（约 20 GB）。

## 3. 服务器：启动训练容器

GB10 是 CPU 和 GPU 共享约 120 GiB 内存，训练前先停掉推理服务，给训练腾出内存：

```bash
docker stop autoglm-vllm
mkdir -p /srv/autoglm/output
```

用服务器上已有的 vLLM 镜像（自带 PyTorch 和 transformers，支持 GB10）起一个常驻容器：

```bash
docker run --gpus all -d \
  --name autoglm-train \
  --ipc=host \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /srv/autoglm/data:/data \
  -v /srv/autoglm/output:/output \
  -v /srv/autoglm/scripts:/scripts \
  --entrypoint sleep \
  nvcr.io/nvidia/vllm:26.10.pre1-py3 infinity

docker exec autoglm-train pip install -U ms-swift
```

| 挂载 | 容器内路径 | 内容 |
|---|---|---|
| `~/.cache/huggingface` | `/root/.cache/huggingface` | 已下载的基座模型，不用重新下载 |
| `/srv/autoglm/data` | `/data` | jsonl 和 `images/` |
| `/srv/autoglm/output` | `/output` | 训练日志、checkpoint、合并后的模型 |
| `/srv/autoglm/scripts` | `/scripts` | 本目录的两个脚本 |

如果 `pip install` 与镜像里的 vLLM 依赖冲突，可以忽略：这个容器只用来训练。也可以改用 NGC 的 `nvcr.io/nvidia/pytorch` 镜像（选一个支持 GB10 的较新版本）。

## 4. 训练

先确认 ms-swift 中 GLM-4.1V 对应的 `model_type`（脚本默认 `glm4_1v`），不对的话用环境变量 `MODEL_TYPE` 改：

```bash
docker exec autoglm-train swift sft --help | grep -A3 model_type
```

先跑几步检查数据和内存，再正式训练。训练时间较长，用 `-d` 在后台运行，日志写到 `/output/autoglm-lora/train.log`：

```bash
# 试跑 20 步
docker exec -it autoglm-train bash /scripts/swift_sft_lora.sh --max_steps 20

# 正式训练（后台）
docker exec -d autoglm-train bash /scripts/swift_sft_lora.sh

# 查看进度
tail -f /srv/autoglm/output/autoglm-lora/train.log
```

可以用环境变量调整参数，例如 `docker exec -d -e EPOCHS=2 -e LR=5e-5 autoglm-train bash /scripts/swift_sft_lora.sh`。可调整的参数见 [swift_sft_lora.sh](swift_sft_lora.sh) 开头。

内存不够（OOM）时：降低 `MAX_LENGTH`（如 8192），或确认其他占内存的服务已停。

## 5. 合并 LoRA 权重

checkpoint 在 `/output/autoglm-lora/v<版本>-<时间>/checkpoint-<步数>`：

```bash
docker exec autoglm-train bash /scripts/swift_export.sh \
  /output/autoglm-lora/v0-xxxx/checkpoint-xxxx \
  /output/autoglm-phone-9b-ft
```

完成后可以删掉训练容器：`docker rm -f autoglm-train`。

## 6. 用 vLLM 部署微调后的模型

把合并后的目录挂载进推理容器，用它替换 `zai-org/AutoGLM-Phone-9B`，`--served-model-name` 不变，客户端代码无需修改：

```bash
docker rm -f autoglm-vllm

docker run --gpus all -d \
  --name autoglm-vllm \
  --ipc=host \
  --restart always \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /srv/autoglm/output/autoglm-phone-9b-ft:/models/autoglm-phone-9b-ft \
  -p 8003:8000 \
  nvcr.io/nvidia/vllm:26.10.pre1-py3 \
  vllm serve /models/autoglm-phone-9b-ft \
  --served-model-name autoglm-phone-9b \
  --allowed-local-media-path / \
  --mm-encoder-tp-mode data \
  --mm-processor-cache-type shm \
  --mm-processor-cache-gb 2 \
  --mm-processor-kwargs '{"max_pixels":5000000}' \
  --max-model-len 25480 \
  --chat-template-content-format string \
  --limit-mm-per-prompt '{"image":10}' \
  --gpu-memory-utilization 0.25 \
  --trust-remote-code \
  --port 8000
```

要回到原始模型，把 `vllm serve` 后面换回 `zai-org/AutoGLM-Phone-9B` 并去掉对应的 `-v` 即可。
