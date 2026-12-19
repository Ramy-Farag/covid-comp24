# EfficientNet-SAM

**CVPR 2024 Workshops · DEF-AI-MIA** · [Paper (PDF)](https://openaccess.thecvf.com/content/CVPR2024W/DEF-AI-MIA/papers/Farag_EfficientNet-SAM_A_Novel_EffecientNet_with_Spatial_Attention_Mechanism_for_COVID-19_CVPRW_2024_paper.pdf) · [DOI](https://doi.org/10.1109/CVPRW63382.2024.00528) · [Training notebook](Training/Training.ipynb) · [Citation](#citation)

This project uses chest CT scans to study COVID-19 detection. The code selects a group of consecutive slices that covers half the scan and shows the most lung tissue. The model scores a sample of these slices and averages the scores for the whole scan.

![The model selects a group of CT slices, uses spatial attention to score each one, then averages the scores.](docs/pipeline.svg)

## Results from the paper

Our team placed fifth in the [2024 COVID-19 Diagnosis Competition](https://ai-medical-image-analysis.github.io/4th/). These validation scores come from Table 1 of the paper.

| Voting method | ROC AUC | Macro-F1 |
| --- | ---: | ---: |
| Simple average | 0.9713 | 93.67% |
| Ranked | 0.9717 | 93.35% |
| Learner-based | 0.9645 | 93.67% |

The paper reports results for EfficientNet-SAM. The [model in this repository](Training/model.py) uses ECA-NFNet-L0 with spatial attention. The notebook averages predictions from 12 slices per scan.

> [!NOTE]
> This code is for research only. It has not been validated for clinical use.

## Quick start

Use Python 3.12. Run these commands in Bash.

```bash
git clone https://github.com/Ramy-Farag/covid-comp24.git
cd covid-comp24
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [CPU tests](tests/test_pipeline.py) check how the code loads slices, scores them and combines the scores. They use synthetic data, so you can run them without CT scans or pretrained weights.

## Data layout

Request the data from the [challenge organizers](https://ai-medical-image-analysis.github.io/4th/). Unpack both datasets into `data/`. If you store them elsewhere, set `COV19D_ROOT` to the full path of the folder that contains both datasets before you start Jupyter.

| Folder | Training and validation folders | Positive label |
| --- | --- | --- |
| `challenge1_data/OriginalDatauncompressed/` | `train`, `valid` | `positive` |
| `challenge2_data/dataset/` | `Train/annotated`, `Valid` | `cov_1` |

Keep the folder names and capitalization as shown. Number the slices in each scan `0.jpg`, `1.jpg`, `2.jpg` and so on. Keep the images, file lists and any output that shows scan paths private.

## Run the notebooks

Run `jupyter lab` from the project folder. Open each notebook in its own folder and run the cells in order.

| Step | Notebook | What it does |
| --- | --- | --- |
| 1 | [Slice selection](step0/SliceSelection.ipynb) | Uses cropped images to estimate lung area and saves the slice ranges in `files/`. |
| 2 | [Filtering](step0/Filtering.ipynb) | Checks slice counts, image sizes and readability. Saves the file lists in `files/filtered/`. |
| 3 | [Training](Training/Training.ipynb) | Saves the models with the best ROC AUC and macro-F1 scores in `checkpoints/`. |

Check the number of scans in each class after filtering. Training uses the original JPEGs from the Challenge 1 training set and both labeled Challenge 2 sets. The notebook uses the Challenge 1 validation set to evaluate the model.

The [default settings](Training/config.py) use 384 × 384 images, 13 scans per batch and 100 epochs. The first run downloads pretrained weights through `timm`.

- If you run out of GPU memory, lower `batch_size` and `valid_batch_size`.
- If you change `slices_per_scan`, use the same value in the filtering notebook and run it again.

## Citation

Ramy Farag and Parth Upadhay contributed equally. See [CITATION.cff](CITATION.cff) or copy the BibTeX below.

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

The preprocessing code builds on [SBBT_COV19D_2023](https://github.com/jesse1029/SBBT_COV19D_2023) by Chih-Chung Hsu and colleagues. You can also view the [original notebooks](https://github.com/Ramy-Farag/covid-comp24/tree/42c44195358d3b0433eb207b6df667e0730d4794).
