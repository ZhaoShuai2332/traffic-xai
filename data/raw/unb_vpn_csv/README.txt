# Data Folder Structure for VPN/Non-VPN Traffic Classification

## Overview

This folder provides all data used for multi-class classification of VPN and non-VPN traffic in our study.  
It contains **CICFlowMeter extracts** and **original data files** as used by the original dataset authors.

**Folders:**
- `ISCXVPN2016/`  
- `VNAT/`

---

## ISCXVPN2016

- **New_CICFlowMeter/**  
  Flow-level CSV files extracted from the original ISCXVPN2016 data using [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter). For multi-interval experiments, this folder may be organized into subfolders (e.g., `15s/`, `30s/`, etc.).
- **Original_ISCXVPN2016_CSVs/**  
  The original data files of Scenario B (as released by the Drapper-Gil et. al.) that were used in their published work.

**Citation:**  
If you use this dataset, please cite:  
Gerard Drapper Gil, Arash Habibi Lashkari, Mohammad Mamun, Ali A. Ghorbani,  
"Characterization of Encrypted and VPN Traffic Using Time-Related Features",  
In Proceedings of the 2nd International Conference on Information Systems Security and Privacy (ICISSP 2016), pages 407-414, Rome, Italy.

---

## VNAT

- **New_CICFlowMeter/**  
  Flow-level CSVs extracted from the original VNAT data using CICFlowMeter.
- **Original/**  
  The data (features, splits, etc.) as released by the S. Jorgensen et al. and used in their paper.

**Citation:**  
If you use this dataset, please cite:  
S. Jorgensen et al.,  
"Extensible Machine Learning for Encrypted Network Traffic Application Labeling via Uncertainty Quantification,"  
IEEE Transactions on Artificial Intelligence, vol. 5, no. 1, pp. 420-433, Jan. 2024,  
doi: [10.1109/TAI.2023.3244168](https://doi.org/10.1109/TAI.2023.3244168)

---

## Notes

- **Folder structure inside each dataset may include subfolders by flow interval or experiment (e.g., `15s/`, `30s/` for ISCXVPN2016).**
- **Preprocessed `.npz` files for model input may be generated using the scripts in this repository.**
- Please use and cite the datasets according to the authors’ guidelines and licenses.

---

## Contact

For questions about processing or structure, contact:  
S Kumar Reddy Mallidi  
satya.cnis@gmail.com

