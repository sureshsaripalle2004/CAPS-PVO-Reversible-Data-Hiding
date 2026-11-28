
# CAPS-PVO: Class-Adaptive Paired-Pixel Pixel Value Ordering for Reversible Data Hiding

**CAPS-PVO** is a reversible data hiding framework designed to improve embedding quality through class-adaptive prediction, paired-pixel processing, and selective overflow handling.

This repository provides the Python implementation, Google Colab notebook, experimental figures, and result tables associated with the CAPS-PVO research work.

---

## 1. Project Overview

Reversible Data Hiding (RDH) enables secret information to be embedded into a digital image while allowing the original image and embedded information to be recovered without any loss.

Prediction-based Pixel Value Ordering (PVO) methods exploit local pixel relationships to embed information while controlling image distortion. However, prediction accuracy, embedding efficiency, and overflow management remain important challenges.

CAPS-PVO addresses these challenges through a class-adaptive paired-pixel framework. It uses prediction contexts and complexity-based classification to adapt embedding decisions to local image characteristics.

The primary objective is to improve marked-image quality while maintaining exact reversibility.

## 2. Key Contributions

The CAPS-PVO implementation incorporates the following components:

- **Checkerboard-based paired-pixel processing:** Divides image pixels into two complementary layers to support independent prediction within each layer.
- **Multi-context prediction:** Uses N4, N12, and N24 neighbourhood contexts to capture different levels of local image information.
- **Complexity-based classification:** Organizes prediction cases into 32 complexity classes.
- **Adaptive embedding selection:** Uses a multiple-choice knapsack formulation to select among prediction and mapping options.
- **Dynamic pixel pairing:** Uses a strip-shift two-dimensional mapping strategy for paired-pixel processing.
- **Selective overflow handling:** Handles overflow cases selectively instead of applying a global pre-shifting operation.
- **Reversible extraction:** Supports recovery of the embedded information and original image.

## 3. Methodology

The CAPS-PVO framework follows a structured embedding and extraction process.

1. **Image preparation:** The input image is prepared for reversible data embedding.
2. **Checkerboard decomposition:** Pixels are separated into two complementary processing layers.
3. **Context-based prediction:** Neighbourhood information is used to estimate pixel values.
4. **Complexity classification:** Prediction cases are assigned to complexity classes.
5. **Adaptive option selection:** Candidate embedding options are selected using a multiple-choice knapsack strategy.
6. **Paired-pixel embedding:** Data embedding is performed using the selected prediction and mapping options.
7. **Overflow management:** Selective overflow handling is applied where necessary.
8. **Data extraction and image recovery:** The extraction procedure recovers the embedded payload and reconstructs the original image.

## 4. Repository Structure

```text
CAPS-PVO-Reversible-Data-Hiding/
│
├── README.md
├── caps.py
├── requirements.txt
│
├── CAPS_PVO_Implementation.ipynb
│
├── src/
│   ├── baseline_ipvo.py
│   ├── caps.py
│   ├── datasets.py  
│
└── results/
    ├── figures/
    └── tables/
```

The filenames shown inside `src/` are illustrative. The actual repository contents should reflect the implementation files included in this project.

## 5. Google Colab Implementation

The complete experimental workflow is provided through Google Colab.

**Open the CAPS-PVO implementation:**

[Google Colab Notebook](https://colab.research.google.com/drive/12sOwrLvkU7i2xpqR7_vf1BN1GReg9ukw?usp=sharing)

The notebook provides the implementation and experimental workflow required to reproduce the reported evaluations.

## 6. Experimental Evaluation

The framework is evaluated using standard image quality and reversible data hiding evaluation procedures.

The experiments described in the accompanying research work include:

- Kodak image benchmark evaluation.
- Classic test images, including Lena, Boat, and Lake.
- Payload-dependent image quality analysis.
- Comparison with existing PVO-based approaches.
- Ablation analysis of the proposed framework components.
- Reversibility verification through randomized experimental trials.

### Evaluation Metrics

The experimental evaluation considers:

- **Payload:** Amount of embedded information.
- **PSNR:** Peak Signal-to-Noise Ratio of the marked image.
- **Embedding distortion:** Changes introduced during embedding.
- **Reversibility:** Successful recovery of the original image and embedded information.

Experimental results and generated visualizations are provided in the `results/` directory.

## 7. Dataset and Test Images

The experiments use standard image benchmarks, including the Kodak image set and classic test images.

The test images are not redistributed in this repository. Users should obtain them from their respective sources and follow the applicable usage and redistribution conditions.

## 8. Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/CAPS-PVO-Reversible-Data-Hiding.git

cd CAPS-PVO-Reversible-Data-Hiding
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## 9. Running the Implementation

The recommended execution environment is Google Colab.

1. Open the Google Colab notebook linked above.
2. Follow the notebook cells in their prescribed order.
3. Provide the required test images.
4. Execute the embedding and extraction procedures.
5. Review the generated evaluation results.

The source code is also organized in the `src/` directory for inspection and reuse.

## 10. Reproducibility

This repository is intended to support transparent inspection and reproduction of the CAPS-PVO experiments.

For reproducibility:

- Use the same test images and preprocessing settings.
- Preserve the experimental parameters specified in the notebook.
- Execute the embedding and extraction procedures using the provided implementation.
- Compare generated metrics with the corresponding result tables.

Results may vary if image inputs, implementation versions, or experimental configurations differ.

## 11. Research Status

This repository accompanies the research work titled:

**Class-adaptive paired-pixel PVO with selective overflow handling for high-fidelity reversible data hiding.**

The repository focuses on implementation and experimental reproducibility. It does not include the manuscript source files.

## 12. Citation

If you use this implementation in your research, please cite the associated research paper when its publication details become available.

A complete citation will be added after publication.

## 13. License

The licensing terms for this repository and its included materials are specified in the `LICENSE` file.
