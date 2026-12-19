# EfficientNet-SAM

**CVPR 2024 Workshops · DEF-AI-MIA** &nbsp; · &nbsp; [Paper (PDF)](https://openaccess.thecvf.com/content/CVPR2024W/DEF-AI-MIA/papers/Farag_EfficientNet-SAM_A_Novel_EffecientNet_with_Spatial_Attention_Mechanism_for_COVID-19_CVPRW_2024_paper.pdf) &nbsp; · &nbsp; [DOI](https://doi.org/10.1109/CVPRW63382.2024.00528) &nbsp; · &nbsp; [Training notebook](Training/Training.ipynb) &nbsp; · &nbsp; [Citation](#citation)

How much of a pulmonary CT scan does a classifier need to see? We find the contiguous half of each scan with the largest estimated lung area, apply **spatial attention** to sampled slices, then average the slice probabilities to score the scan.

![CT slices pass through area-based selection and spatial attention. The mean of the slice probabilities gives one scan score.](docs/pipeline.svg)

## Paper results

The team placed **5th** in the [2024 COVID-19 Diagnosis Competition](https://ai-medical-image-analysis.github.io/4th/). Table 1 of the paper reports the following validation results.

| Voting method | ROC AUC | Macro-F1 |
| --- | ---: | ---: |
| Simple average | 0.9713 | **93.67%** |
| Ranked | **0.9717** | 93.35% |
| Learner-based | 0.9645 | **93.67%** |

The [released model](Training/model.py) uses **ECA-NFNet-L0** with a spatial attention layer. The notebook implements mean voting with 12 sampled slices per scan. The table summarizes the published EfficientNet-SAM experiments and should be cited as paper results.

> [!NOTE]
> This is research code for the challenge datasets. It has no clinical validation for patient care.

## Quick start

Use Python 3.12 in a fresh environment. These commands use a POSIX shell.

```bash
git clone https://github.com/Ramy-Farag/covid-comp24.git
cd covid-comp24
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [CPU tests](tests/test_pipeline.py) use synthetic inputs and random weights. They check slice loading, the attention model and scan-level voting without patient data or pretrained weights.

## Data layout

Obtain the challenge data through the [organizers](https://ai-medical-image-analysis.github.io/4th/) under the applicable terms. Place the extracted directories under `data/`, or set `COV19D_ROOT` to their absolute parent path before launching Jupyter.

| Input under the data root | Split markers | Positive class |
| --- | --- | --- |
| `challenge1_data/OriginalDatauncompressed/` | `train`, `valid` | `positive` |
| `challenge2_data/dataset/` | `Train/annotated`, `Valid` | `cov_1` |

Keep the original directory names and case. Each scan folder should contain consecutively numbered slices beginning with `0.jpg`. Check the class counts printed by the filtering notebook. Keep images, manifests and any notebook outputs containing scan paths private.

## Run the notebooks

Start `jupyter lab` from the repository root. Run each notebook from its own directory, in order.

| Step | Notebook | Output |
| --- | --- | --- |
| 1 | [Slice selection](step0/SliceSelection.ipynb) | Cropped copies for area estimation and per-scan ranges under `files/` |
| 2 | [Filtering](step0/Filtering.ipynb) | Manifests under `files/filtered/` after checking slice counts, readability and dimensions |
| 3 | [Training](Training/Training.ipynb) | Separate best checkpoints by ROC AUC and macro-F1 under `checkpoints/` |

The training loader reads **original JPEGs** from the selected ranges. It combines Challenge 1 training with both labeled Challenge 2 splits and holds out Challenge 1 validation. The model learns a spatial weight from the channel mean and maximum, blends the weighted and original features equally, then pools them for classification.

[Training settings](Training/config.py) default to 384 × 384 inputs, 13 scans per batch and 100 epochs. Lower the two batch sizes for smaller GPUs. If you change the number of slices per scan, match the minimum in the filtering notebook and rerun it. The first training run requests pretrained weights through `timm`.

## Citation

Ramy Farag and Parth Upadhay contributed equally. The [citation metadata](CITATION.cff) and BibTeX below follow the published title.

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{farag2024efficientnetsam,
  author    = {Farag, Ramy and
               Upadhay, Parth and
               Demby's, Jacket and
               Gao, Yixiang and
               Garces Montoya, Katherin and
               Tousi, Seyed Mohamad Ali and
               Omotara, Gbenga and
               DeSouza, Guilherme N.},
  title     = {{EfficientNet-SAM: A Novel EffecientNet with Spatial Attention Mechanism for COVID-19 Detection in Pulmonary CT Scans}},
  booktitle = {2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {5200--5206},
  year      = {2024},
  doi       = {10.1109/CVPRW63382.2024.00528}
}
```

</details>

The preprocessing builds on [SBBT_COV19D_2023](https://github.com/jesse1029/SBBT_COV19D_2023) by Chih-Chung Hsu and colleagues. The [earlier code snapshot](https://github.com/Ramy-Farag/covid-comp24/tree/42c44195358d3b0433eb207b6df667e0730d4794) preserves the original notebooks and environment paths.
