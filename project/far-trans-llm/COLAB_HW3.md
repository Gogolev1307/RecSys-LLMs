# HW3: matched BUY-only run on Colab T4

Select **Runtime → Change runtime type → T4 GPU**. Upload
`hw3_colab_bundle.zip` to `/content/` in the Files pane. The bundle contains
the four original data CSVs, frozen baseline files and archived HW2 reference
artifacts. Keep the notebook, bundle and user-level outputs private. No token
is needed for the public checkpoint.

## 1. Set up and verify the reference

```bash
%%bash
set -euo pipefail
unzip -tq /content/hw3_colab_bundle.zip
unzip -nq /content/hw3_colab_bundle.zip -d /content/hw3
cd /content/hw3/project/far-trans-llm
python -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 safetensors==0.8.0
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.get_device_name(0) == "Tesla T4", "Select T4"; print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
python compare_hw3.py --buy-sell-dir outputs/hw2_buy_sell_full
```

Use Colab's CUDA PyTorch; HW2 logged `2.14.1+cu130` / CUDA `13.0`. If
Colab's build differs, record the drift (the report flags it); it can affect
completions and timings. Do not silently use different precision or hardware.

## 2. Run one real BUY-only generation

```bash
%%bash
set -euo pipefail
cd /content/hw3/project/far-trans-llm
python run_hw3.py smoke
```

The smoke downloads the pinned model (~1.5 GB) and uses the same preselected
user as the HW2 smoke. Only the BUY prompt is sent to the model. Require
`valid_real_inference`; if it fails, inspect the logs rather than tweak prompts
or settings. The smoke has no evaluation score.

## 3. Run all 100 users and download results

In the **same runtime** (the full run uses the downloaded model weights but
a new generation cache):

```bash
%%bash
set -euo pipefail
cd /content/hw3/project/far-trans-llm
python run_hw3.py full
python compare_hw3.py --buy-sell-dir outputs/hw2_buy_sell_full \
  --buy-only-dir outputs/hw3_buy_only_full | tee outputs/hw3_comparison.md
python analyze_hw3.py --buy-sell-dir outputs/hw2_buy_sell_full \
  --buy-only-dir outputs/hw3_buy_only_full > outputs/hw3_failure_analysis.json
zip -q -r /content/hw3_buy_only_results.zip \
  outputs/hw3_buy_only_smoke outputs/hw3_buy_only_full \
  outputs/hw3_comparison.md outputs/hw3_failure_analysis.json -x '*/generation_cache/*'
unzip -tq /content/hw3_buy_only_results.zip
```

Download `/content/hw3_buy_only_results.zip` before disconnecting. For an
intentional rerun, use a fresh `--output-dir` and update the commands that
consume it (`full` also supports `--smoke-dir`). Do not overwrite HW2 outputs.
