# Interactive FFF Orientation and Mechanical Property Explorer

**Course:** ME455 – Manufacturing of Polymeric Structures (METU)  
**Group:** Group 7  
**Group Members:**
* Muhammet Tahir Yıldırım – 2631877
* Tunç Özgür – 2631398

---

## 1. Project Overview
This repository contains an interactive Python/Jupyter Notebook simulator that models the in-plane tensile mechanical anisotropy of Fused Filament Fabrication (FFF) 3D-printed polymers. Using interactive sliders and orientation presets, users can vary material selection, raster angle (θ<sub>r</sub>), loading angle (θ<sub>L</sub>), infill density (ρ), bonding quality (b), and layer height (h) to observe real-time updates across:
* **Key Mechanical Metrics:** Effective elastic modulus (E<sub>eff</sub>), ultimate tensile strength (σ<sub>UTS</sub>), fracture strain (ε<sub>f</sub>), anisotropy ratio (E<sub>1</sub>/E<sub>2</sub>), and predicted failure mode.
* **Three Live Visualizations:** Specimen raster/loading schematic, representative stress–strain curve (with 0°, 45°, and 90° references), and a 360° polar anisotropy diagram.

### Repository Contents
* `last version o polymer fff project.ipynb` – Working interactive Jupyter Notebook model and editable Python source code.
* `fff_anisotropy_model.py` – Plain Python editable source script of the model and interactive dashboard.
* `materials_data.csv` – Standalone baseline orthotropic material property dataset (also embedded directly inside the notebook for one-click cloud execution).
* `README.md` – Project documentation, governing equations, assumptions, dependencies, reproduction guide, and references.

---

## 2. Model Description & Governing Equations
The simulator models a unidirectional FFF-printed polymer layer as a homogenized 2D orthotropic continuum under static uniaxial in-plane tension.

### Directional Mechanics
* **Relative Orientation Angle:**  
  Δθ = (θ<sub>L</sub> − θ<sub>r</sub>) mod 180°
* **Effective Elastic Modulus (2D Orthotropic Compliance Transformation):**  
  1 / E<sub>eff</sub>(Δθ) = cos<sup>4</sup>(Δθ)/E<sub>1</sub> + (1/G<sub>12</sub> − 2ν<sub>12</sub>/E<sub>1</sub>) · cos<sup>2</sup>(Δθ)sin<sup>2</sup>(Δθ) + sin<sup>4</sup>(Δθ)/E<sub>2</sub>
* **Ultimate Tensile Strength (Uniaxial Tsai–Hill Failure Criterion):**  
  σ<sub>UTS</sub>(Δθ) = [cos<sup>4</sup>(Δθ)/X<sup>2</sup> + (1/S<sup>2</sup> − 1/X<sup>2</sup>) · cos<sup>2</sup>(Δθ)sin<sup>2</sup>(Δθ) + sin<sup>4</sup>(Δθ)/Y<sup>2</sup>]<sup>−1/2</sup>
* **Linear Elastic Stress–Strain Relation:**  
  σ = E<sub>eff</sub>(Δθ) · ε &nbsp; *(up to yield strain ε<sub>y</sub> = 0.72 · σ<sub>UTS</sub> / E<sub>eff</sub>)*
* **Directional Fracture Strain:**  
  ε<sub>f</sub>(Δθ) = max(ε<sub>f1</sub>·cos<sup>2</sup>(Δθ) + ε<sub>f2</sub>·sin<sup>2</sup>(Δθ), &nbsp; 1.18 · σ<sub>UTS</sub> / E<sub>eff</sub>)

### Manufacturing & Process Scaling
Before computing directional properties, baseline material constants are scaled by infill density (ρ = Infill % / 100), layer height (h in mm), and bonding quality (b ∈ [0.30, 1.00]):
* **Infill Scaling (Gibson–Ashby Power Law):** f<sub>infill,E</sub> = ρ<sup>1.60</sup>, &nbsp; f<sub>infill,S</sub> = ρ<sup>1.30</sup>
* **Layer Height Scaling:** f<sub>h,long</sub> = clip(1 − 0.25(h − 0.20), 0.90, 1.04), &nbsp; f<sub>h,trans</sub> = clip(1 − 0.55(h − 0.20), 0.78, 1.08)
* **Bonding Quality Scaling:** f<sub>bond,long</sub> = 0.85 + 0.15b, &nbsp; f<sub>bond,trans</sub> = 0.35 + 0.65b
* **Fracture Strain Scaling:** ε<sub>f1</sub> ∝ (0.80 + 0.20b), &nbsp; ε<sub>f2</sub> ∝ (0.50 + 0.50b)

### Baseline Material Database
Reference properties correspond to **100% infill**, **0.20 mm layer height**, and **ideal bonding (b = 1.0)** (representative literature assumptions):

| Material | E<sub>1</sub> (GPa) | E<sub>2</sub> (GPa) | G<sub>12</sub> (GPa) | ν<sub>12</sub> | X (MPa) | Y (MPa) | S (MPa) | ε<sub>f1</sub> (%) | ε<sub>f2</sub> (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PLA** | 3.50 | 2.40 | 1.25 | 0.36 | 60.0 | 38.0 | 26.0 | 3.5 | 2.2 |
| **ABS** | 2.30 | 1.65 | 0.85 | 0.38 | 42.0 | 26.0 | 20.0 | 6.0 | 3.5 |
| **PETG** | 2.15 | 1.75 | 0.78 | 0.37 | 50.0 | 36.0 | 24.0 | 7.5 | 4.5 |
| **PA12 (Nylon)** | 1.80 | 1.45 | 0.65 | 0.40 | 48.0 | 34.0 | 23.0 | 15.0 | 9.0 |

---

## 3. Model Assumptions & Limitations

| Assumption | Limitation |
| :--- | :--- |
| Representative material properties and empirical process factors | No experimental validation; absolute values and accuracy remain uncertain |
| Static, uniaxial in-plane tension | Compression, bending, fatigue, and Z-axis delamination are excluded |
| Nozzle temperature, print speed, and fan effects combined into bonding quality (b) | No independent heat-transfer or rheological model |
| Homogenized continuum; pattern-independent infill scaling | No explicit voids, external perimeters, shells, or infill-pattern geometry |
| Unidirectional raster orientation | Alternating layups, such as ±45°, are not covered |
| Linear elasticity and representative stress–strain curves | Post-yield behavior is illustrative only |
| Rule-based failure mode labels (≤ 20°, 20°–65°, > 65°) | Qualitative guidance, not actual failure simulation |
| Residual stress, creep, and moisture effects neglected | Thermal warping, time-dependent, and moisture-related deformation are not captured |

---

## 4. Software Dependencies
* **Python** 3.8+ (compatible with standard CPython and browser-based **Pyodide / JupyterLite**)
* **Jupyter Notebook / JupyterLab** (or **Google Colab** / **Try Jupyter**)
* **NumPy** (`numpy`)
* **Matplotlib** (`matplotlib`)
* **IPyWidgets** (`ipywidgets` — installed automatically by Cell 1 via `%pip install -q ipywidgets`)

---

## 5. How to Run & Reproduce an Example

### Running the Notebook
1. Download or clone this repository.
2. Open `last version o polymer fff project.ipynb` in **JupyterLab / Jupyter Notebook**, **Google Colab**, or **Try Jupyter (`jupyter.org/try-jupyter/lab/`)**.
3. Run **Cell 1** (`%pip install -q ipywidgets`), then run **Cell 2** (or select **Run → Run All Cells**).
4. The interactive dashboard will render directly below Cell 2.

### Reproducing Example: PLA Orientation & Bonding Comparison
1. Keep the default baseline settings: **Material = `PLA`**, **Infill Density = `100%`**, **Layer Height = `0.20 mm`**, and **Bonding Quality = `0.90`**.
2. Click the **`0° Longitudinal`**, **`45° Off-Axis`**, and **`90° Transverse`** presets to record E<sub>eff</sub> and σ<sub>UTS</sub>.
3. Lower **Bonding Quality** to `0.50` and repeat the three presets.

**Expected Outputs:**

| Orientation (Δθ) | E<sub>eff</sub> at b = 0.90 (GPa) | σ<sub>UTS</sub> at b = 0.90 (MPa) | σ<sub>UTS</sub> at b = 0.50 (MPa) | Predicted Failure Mode |
| :---: | :---: | :---: | :---: | :--- |
| **0°** | 3.45 | 59.1 | 55.5 | Axial Filament Fracture |
| **45°** | 2.89 | 40.1 | 29.0 | Inter-Bead Shear Splitting |
| **90°** | 2.24 | 35.5 | 25.7 | Transverse Inter-Bead Debonding |

---

## 6. References
* Leśniowski, J., Stawiarski, A., & Barski, M. (2025). Enhancing the Performance of FFF-Printed Parts: A Review of Reinforcement and Modification Strategies for Thermoplastic Polymers. *Materials*, 18(22), 5185. https://doi.org/10.3390/ma18225185
* UltiMaker PLA – Material Properties: https://ultimaker.com/materials/pla/
* UltiMaker ABS – Material Properties: https://ultimaker.com/materials/abs/
* UltiMaker PETG – Material Properties: https://ultimaker.com/materials/petg/
* Fiberlogy Nylon PA12 – Technical Specifications: https://fiberlogy.com/en/filaments/nylon-en/nylon-pa12-en/

*Note: These sources serve as example property benchmarks. Model inputs are representative assumptions and are not directly calibrated or experimentally validated against these data.*
