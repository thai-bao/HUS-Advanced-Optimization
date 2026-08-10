# HUS-Advanced-Optimization

Du an nghien cuu toi uu hoa nang cao cho bai toan du doan muc do nghiem trong lo hong bao mat CVSS, gom:

- Hoi quy tuyen tinh voi MSE + Ridge (du doan diem CVSS Base Score lien tuc).
- Hoi quy Softmax da lop voi Cross-Entropy + Ridge (du doan CVSS Severity: Low/Medium/High/Critical).
- Mo rong Lasso (L1) cho bai toan hoi quy tuyen tinh bang ISTA.

Tat ca thuat toan toi uu duoc cai dat thu cong (khong dung optimizer co san):

- Gradient Descent (GD)
- Stochastic Gradient Descent (mini-batch SGD)
- Accelerated Gradient Descent (AGD, Nesterov)
- Newton's Method

Moi thuat toan smooth (GD, AGD, Newton) ho tro 2 che do buoc nhay:

- Fixed step size
- Backtracking line search (Armijo)

## 1. Cau truc du an

```
HUS-Advanced-Optimization/
|-- config/
|   `-- settings.yaml
|-- data/
|   `-- raw/
|-- outputs/
|   |-- figures/
|   `-- tables/
|-- src/
|   |-- data/
|   |   `-- preprocess.py
|   |-- experiments/
|   |   |-- baselines.py
|   |   |-- metrics.py
|   |   `-- runner.py
|   |-- models/
|   |   `-- objectives.py
|   |-- optim/
|   |   |-- agd.py
|   |   |-- gd.py
|   |   |-- ista.py
|   |   |-- line_search.py
|   |   |-- newton.py
|   |   `-- sgd.py
|   |-- utils/
|   |   |-- plotting.py
|   |   `-- seed.py
|   `-- main.py
|-- requirements.txt
`-- README.md
```

## 2. Du lieu

- Nguon du lieu: Kaggle "NVD CVE CVSS KEV EPSS Vulnerabilities 2020-2026".
- Dat file CSV vao: `data/raw/`
- Mac dinh ten file trong config:

`data/raw/nvd_cve_cvss_kev_epss_vulnerabilities_2020_2026.csv`

Pipeline se:

- Loc ban ghi CVSS v3.1 (neu cot version ton tai).
- Lay 8 thuoc tinh ky thuat:
	- attack vector
	- attack complexity
	- privileges required
	- user interaction
	- scope
	- confidentiality impact
	- integrity impact
	- availability impact
- Anh xa ve gia tri so theo trong so CVSS v3.1.
- Tao 2 nhan muc tieu:
	- `y_reg`: Base Score (0-10)
	- `y_cls`: Severity (Low/Medium/High/Critical)
- Chia train/val/test theo ti le trong `config/settings.yaml`.

## 3. Cai dat moi truong

```bash
pip install -r requirements.txt
```

## 4. Chay thuc nghiem

```bash
python -m src.main --config config/settings.yaml
```

Che do theo huong dan tung buoc (gradient check, quet learning-rate, pick-best, ve theo iteration/time):

```bash
python -m src.main --workflow guided --config config/settings.yaml
```

Sau khi chay xong, ket qua duoc ghi vao:

- Bang:
	- `outputs/tables/regression_results.csv`
	- `outputs/tables/softmax_results.csv`
	- `outputs/tables/lasso_coefficients.csv`
- Bieu do hoi tu:
	- `outputs/figures/linear_convergence.png`
	- `outputs/figures/softmax_convergence.png`
	- `outputs/figures/guided_linear_compare_iteration.png`
	- `outputs/figures/guided_linear_compare_time.png`

## 5. Doi chieu voi sklearn

Da tich hop baseline:

- `LinearRegression`
- `Ridge`
- `LogisticRegression(multi_class="multinomial")`

Bang ket qua se hien thi dong baseline de so sanh chat luong du doan voi cac thuat toan tu cai dat.

## 6. Ghi chu hoc thuat quan trong

- MSE + Ridge co Hessian hang so theo tham so, vi vay Newton co xu huong hoi tu rat nhanh (co the dat nghiem trong 1 buoc voi step=1 trong dieu kien ly tuong).
- Softmax + Ridge co Hessian phu thuoc tham so, Newton se hoi tu dan qua nhieu buoc.
- ISTA tao nghiem thua, ho tro nhan dien thuoc tinh CVSS it anh huong (he so gan 0).

## 7. Tinh chinh tham so

Chinh sua file `config/settings.yaml`:

- `models.linear.l2_reg`, `models.linear.l1_reg`
- `models.softmax.l2_reg`
- `optimizers.gd`, `optimizers.sgd`, `optimizers.agd`, `optimizers.newton`
- `optimizers.line_search` cho Armijo
- `project.standardize` (true/false)

## 8. Huong phat trien tiep

- Them cac lich hoc toc do hoc (cosine, polynomial decay) cho SGD.
- Bo sung mini-batch Newton / quasi-Newton (BFGS, L-BFGS) cho Softmax.
- Tinh va ve gap toi uu: $f(x_k) - f(x^*)$ de phan tich toc do hoi tu ro hon.
