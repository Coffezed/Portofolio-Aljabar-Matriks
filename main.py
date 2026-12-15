import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Portofolio Aljabar Matriks - Listrik Kos",
    layout="wide",
)

MATRIX_A = np.array(
    [
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
    ],
    dtype=float,
)
NULL_V = np.array([1.0, -1.0, -1.0, 1.0])
B_BARU = np.array([12.0, 18.0, 6.0, 8.0])

NODE_NAMES = ["Simpul A", "Simpul B", "Simpul C", "Simpul D"]
BRANCH_NAMES = ["x1 (A ke B)", "x2 (A ke C)", "x3 (D ke B)", "x4 (D ke C)"]
MENU_ITEMS = [
    "Beranda",
    "Model dan Rank",
    "Dependensi",
    "Konsistensi dan Null",
    "Norma Minimum",
    "Kuadrat Terkecil",
    "Eigen",
    "Transformasi",
    "Dekomposisi",
    "Referensi",
]


def clean(x):
    return np.round(np.asarray(x, dtype=float), 4) + 0.0


def latex_vec(v):
    return r"\begin{bmatrix}" + r"\\".join(f"{x:g}" for x in clean(v)) + r"\end{bmatrix}"


def latex_mat(m):
    rows = [" & ".join(f"{x:g}" for x in r) for r in clean(m)]
    return r"\begin{bmatrix}" + r"\\".join(rows) + r"\end{bmatrix}"


def tabel(data, index=None, columns=None):
    st.dataframe(pd.DataFrame(data, index=index, columns=columns), width="stretch")


def lu_tanpa_pivot(a):
    n = len(a)
    lower = np.eye(n)
    upper = a.astype(float).copy()
    for k in range(n - 1):
        if abs(upper[k, k]) < 1e-12:
            continue
        for i in range(k + 1, n):
            lower[i, k] = upper[i, k] / upper[k, k]
            upper[i] = upper[i] - lower[i, k] * upper[k]
    return lower, upper


st.title("Portofolio Aljabar Matriks")
st.caption(
    "Distribusi arus pada jaringan listrik rumah kos "
    "menggunakan sistem persamaan matriks 4 x 4"
)

st.markdown(
    """
    <style>
    div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        width: 100%;
        max-width: 100%;
        justify-content: space-between;
        padding: 0.5rem 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 999px;
        background: rgba(128, 128, 128, 0.12);
        margin: 0.75rem 0 1.5rem 0;
    }
    div[role="radiogroup"] label {
        border-radius: 999px;
        flex: 1 1 auto;
        justify-content: center;
        padding: 0.6rem 1rem;
        font-size: 1.1rem;
        margin: 0 !important;
        white-space: nowrap;
        cursor: pointer;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background: rgba(128, 128, 128, 0.25);
        font-weight: 650;
    }
    div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    section[data-testid="stSidebar"] [data-testid="stForm"] {
        min-height: 0;
        box-sizing: border-box;
        padding: 1.25rem;
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 1rem;
    }
    section[data-testid="stSidebar"] [data-testid="stForm"] > div {
        gap: 1.25rem;
    }
    section[data-testid="stSidebar"] [data-testid="stForm"] h2 {
        font-size: 1.65rem;
    }
    section[data-testid="stSidebar"] [data-testid="stForm"] label {
        font-size: 1.2rem;
    }
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
        min-height: 3.5rem;
        font-size: 1.2rem;
    }
    section[data-testid="stSidebar"] [data-testid="stForm"] button {
        min-height: 3.5rem;
        font-size: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar.form("current_values_form"):
    st.header("Arus Simpul (Ampere)")
    b1 = st.number_input("Simpul A", value=12.0, step=1.0)
    b2 = st.number_input("Simpul B", value=14.0, step=1.0)
    b3 = st.number_input("Simpul C", value=6.0, step=1.0)
    b4 = st.number_input("Simpul D", value=8.0, step=1.0)
    calculate = st.form_submit_button(
        "Hitung ulang",
        width="stretch",
        type="primary",
    )

if calculate:
    st.sidebar.success("Perhitungan diperbarui.")

vector_b = np.array([b1, b2, b3, b4], dtype=float)
rank_a = np.linalg.matrix_rank(MATRIX_A)
rank_augmented = np.linalg.matrix_rank(np.column_stack((MATRIX_A, vector_b)))
is_consistent = rank_a == rank_augmented
nullity = MATRIX_A.shape[1] - rank_a
a_pinv = np.linalg.pinv(MATRIX_A)

menu = st.radio(
    "Navigasi utama",
    MENU_ITEMS,
    horizontal=True,
    label_visibility="collapsed",
    width="stretch",
)


if menu == "Beranda":
    st.header("Beranda")
    st.write("Pilih tugas pada menu di atas untuk melihat hasilnya.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Ukuran matriks", "4 x 4")
    col2.metric("Rank A", str(rank_a))
    col3.metric("Nullity A", str(nullity))
    st.info("Isi arus simpul di sidebar, lalu tekan Hitung ulang.")

elif menu == "Model dan Rank":
    st.header("Model dan Rank")
    st.write(
        f"Simpul A menerima {b1:g} A, Simpul B mengeluarkan {b2:g} A, "
        f"Simpul C mengeluarkan {b3:g} A, dan Simpul D menerima {b4:g} A."
    )
    st.latex(
        r"\begin{cases} x_1+x_2=b_1 & \text{(Simpul A)}\\"
        r" x_1+x_3=b_2 & \text{(Simpul B)}\\"
        r" x_2+x_4=b_3 & \text{(Simpul C)}\\"
        r" x_3+x_4=b_4 & \text{(Simpul D)} \end{cases}"
        r"\;\Longrightarrow\; A\mathbf{x}=\mathbf{b}"
    )
    st.write("Kolom A adalah kabel, baris A adalah simpul.")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Matriks A")
        tabel(MATRIX_A.astype(int), NODE_NAMES, BRANCH_NAMES)
    with col2:
        st.subheader("Vektor b")
        tabel(vector_b, NODE_NAMES, ["Arus (A)"])

    st.write(
        f"Rank A = {rank_a}, rank [A | b] = {rank_augmented}, nullity A = {nullity}"
    )
    if is_consistent:
        st.success("Sistem konsisten. Karena rank A kurang dari 4, solusinya tidak tunggal.")
    else:
        st.warning("Sistem tidak konsisten, tidak ada x yang memenuhi semua persamaan.")

elif menu == "Dependensi":
    st.header("Dependensi Linier")
    st.write("Hasil OBE menunjukkan kolom 4 bukan kolom pivot:")
    st.latex(
        r"\text{RREF}(A)="
        + latex_mat(np.array([[1, 0, 0, -1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]]))
    )
    st.write("Relasi antar kolom:")
    st.latex(
        r"\mathbf{c}_4=-\mathbf{c}_1+\mathbf{c}_2+\mathbf{c}_3"
        r"\iff \mathbf{c}_1-\mathbf{c}_2-\mathbf{c}_3+\mathbf{c}_4=\mathbf{0}"
    )
    st.write("Jadi kolom A bergantung linier. Basis ruang kolom diambil dari kolom pivot.")
    st.latex(
        r"\operatorname{rank}(A)=3,\quad \dim(\operatorname{Col}(A))=3,\quad "
        r"\mathcal{B}=\{\mathbf{c}_1,\mathbf{c}_2,\mathbf{c}_3\}"
    )
    tabel(MATRIX_A[:, :3].astype(int), NODE_NAMES, BRANCH_NAMES[:3])
    st.caption("Artinya pola arus pada satu kabel bisa dibentuk dari kabel lainnya.")

elif menu == "Konsistensi dan Null":
    st.header("Konsistensi dan Ruang Null")
    st.write("Syarat konsistensi:")
    st.latex(r"b_1-b_2-b_3+b_4=0 \iff b_1+b_4=b_2+b_3")

    compatibility_value = vector_b[0] - vector_b[1] - vector_b[2] + vector_b[3]
    st.write(f"Nilai syarat untuk b saat ini: {compatibility_value:g}")
    if is_consistent:
        st.success("Syarat terpenuhi. Solusinya tak hingga banyak dengan satu parameter.")
    else:
        st.error("Syarat tidak terpenuhi, sistem tidak konsisten.")

    st.write("Dari Ax = 0 dengan x4 = t, diperoleh ruang null:")
    st.latex(
        r"\operatorname{Null}(A)=\operatorname{span}\left\{"
        + latex_vec(NULL_V)
        + r"\right\}"
    )
    st.caption("Vektor ini adalah arus sirkulasi di loop jaringan yang tidak mengubah arus tiap simpul.")

    if is_consistent:
        x_p = np.array([b1 - b3, b3, b4, 0.0])
        t_min = max(0.0, -x_p[0])
        t_max = min(x_p[1], x_p[2])
        st.subheader("Solusi umum")
        st.latex(
            r"\mathbf{x}=\mathbf{x}_p+t\,\mathbf{v}_h="
            + latex_vec(x_p)
            + "+t"
            + latex_vec(NULL_V)
            + r",\quad t\in\mathbb{R}"
        )
        if t_min <= t_max:
            st.latex(rf"x_i\ge 0 \;\Longrightarrow\; {t_min:g}\le t\le {t_max:g}\ \text{{Ampere}}")
        else:
            st.warning("Tidak ada nilai t yang membuat semua arus tidak negatif.")

elif menu == "Norma Minimum":
    st.header("Norma Minimum")
    st.write("Vektor null tegak lurus terhadap setiap baris A:")
    tabel({"Baris A dikali v": MATRIX_A @ NULL_V}, NODE_NAMES)
    st.latex(r"A\mathbf{v}=\mathbf{0} \Longrightarrow \mathbf{v}=t" + latex_vec(NULL_V))

    solution = a_pinv @ vector_b
    st.write("Solusi norma minimum tegak lurus terhadap vektor null:")
    tabel({"Kabel": BRANCH_NAMES, "Arus (A)": solution})
    col1, col2, col3 = st.columns(3)
    col1.metric("Hasil kali titik x dan v", f"{float(solution @ NULL_V):.4f}")
    col2.metric("Norma x", f"{np.linalg.norm(solution):.4f}")
    col3.metric("Norma residual", f"{np.linalg.norm(vector_b - MATRIX_A @ solution):.4f}")
    if not is_consistent:
        st.caption("Karena b tidak konsisten, hasil di atas adalah solusi kuadrat terkecil.")

elif menu == "Kuadrat Terkecil":
    st.header("Kuadrat Terkecil")
    st.write("Beban Simpul B diubah dari 14 A menjadi 18 A:")
    st.latex(
        r"\mathbf{b}_{\text{baru}}="
        + latex_vec(B_BARU)
        + r"\quad (12+8\neq 18+6)"
    )
    ata = MATRIX_A.T @ MATRIX_A
    atb = MATRIX_A.T @ B_BARU
    st.write("Persamaan normal:")
    st.latex(
        r"A^{T}A=" + latex_mat(ata) + r",\quad A^{T}\mathbf{b}=" + latex_vec(atb)
    )
    x_hat = a_pinv @ B_BARU
    residual = B_BARU - MATRIX_A @ x_hat
    st.write("A^T A singular, jadi diambil solusi dengan norma minimum:")
    st.latex(r"\hat{\mathbf{x}}^{+}=" + latex_vec(x_hat) + r"\ \text{A}")
    st.latex(
        r"\mathbf{r}=\mathbf{b}_{\text{baru}}-A\hat{\mathbf{x}}^{+}=" + latex_vec(residual)
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Norma residual", f"{np.linalg.norm(residual):.4f}")
    col2.metric("Cek A^T r (harus 0)", f"{np.max(np.abs(MATRIX_A.T @ residual)):.1e}")
    col3.metric("Norma x", f"{np.linalg.norm(x_hat):.4f}")
    st.caption("Residual tegak lurus terhadap ruang kolom A, sehingga A^T r bernilai nol.")

elif menu == "Eigen":
    st.header("Eigen dan Diagonalisasi")
    eigenvalues, eigenvectors = np.linalg.eigh(MATRIX_A)
    order = np.argsort(-eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    st.latex(
        r"\det(A-\lambda I)=\lambda(\lambda-2)(\lambda^{2}-2)=0"
        r"\;\Longrightarrow\; \lambda\in\{2,\ \sqrt{2},\ 0,\ -\sqrt{2}\}"
    )
    col1, col2 = st.columns(2)
    col1.write("Nilai eigen (numerik):")
    col1.write(clean(eigenvalues))
    col2.write("Vektor eigen (tiap kolom, sudah dinormalkan):")
    col2.dataframe(
        pd.DataFrame(clean(eigenvectors), columns=[f"v{i + 1}" for i in range(4)]),
        width="stretch",
    )
    p_mat = eigenvectors
    d_mat = np.diag(eigenvalues)
    error = np.linalg.norm(MATRIX_A - p_mat @ d_mat @ np.linalg.inv(p_mat))
    st.latex(r"A=PDP^{-1}")
    st.metric("Selisih A dan PDP^-1", f"{error:.1e}")
    st.caption("A simetris, jadi vektor eigennya saling tegak lurus.")

elif menu == "Transformasi":
    st.header("Transformasi Linier")
    st.latex(
        r"T(\mathbf{x})=A\mathbf{x}="
        r"\begin{bmatrix}x_1+x_2\\x_1+x_3\\x_2+x_4\\x_3+x_4\end{bmatrix}"
    )
    st.latex(
        r"\ker(T)=\operatorname{span}\left\{" + latex_vec(NULL_V) + r"\right\}"
    )
    st.latex(
        r"\operatorname{Range}(T)=\operatorname{span}\left\{"
        + ",".join(latex_vec(MATRIX_A[:, j]) for j in range(3))
        + r"\right\}"
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Rank T", str(rank_a))
    col2.metric("Nullity T", str(nullity))
    col3.metric("Dimensi domain", str(rank_a + nullity))
    st.latex(r"\operatorname{rank}(T)+\operatorname{nullity}(T)=3+1=4")

elif menu == "Dekomposisi":
    st.header("Dekomposisi")
    lower, upper = lu_tanpa_pivot(MATRIX_A)
    st.subheader("Dekomposisi LU")
    st.latex(r"L=" + latex_mat(lower) + r",\quad U=" + latex_mat(upper))
    pivots = np.diag(upper)
    st.write("Pivot (diagonal U):", clean(pivots).tolist())
    if np.any(np.abs(pivots) < 1e-12):
        st.warning("Ada pivot nol di posisi (4,4), sesuai rank A = 3.")
    st.metric("Selisih A dan LU", f"{np.linalg.norm(MATRIX_A - lower @ upper):.1e}")

    st.subheader("Nilai singular")
    singular_values = np.linalg.svd(MATRIX_A, compute_uv=False)
    st.latex(r"\sigma_1=2,\quad \sigma_2=\sigma_3=\sqrt{2},\quad \sigma_4=0")
    st.write("Nilai singular (numerik):", clean(singular_values).tolist())
    st.caption("A simetris, jadi nilai singularnya sama dengan nilai mutlak nilai eigen.")

    st.subheader("Pseudoinvers")
    st.latex(r"A^{+}=\frac{1}{8}" + latex_mat(a_pinv * 8))
    st.latex(r"\mathbf{x}^{+}=A^{+}\mathbf{b}=" + latex_vec(a_pinv @ vector_b))

    st.subheader("Sparsitas dan penyimpanan")
    n = MATRIX_A.shape[0]
    nnz = int(np.count_nonzero(MATRIX_A))
    zero_count = MATRIX_A.size - nnz
    dense_bytes = MATRIX_A.size * 8
    csr_bytes = nnz * 8 + nnz * 4 + (n + 1) * 4
    st.metric(
        "Sparsitas A",
        f"{zero_count / MATRIX_A.size * 100:.1f}%",
        f"{zero_count} dari {MATRIX_A.size} elemen bernilai nol",
        delta_color="off",
    )
    col1, col2 = st.columns(2)
    col1.metric("Memori dense (float64)", f"{dense_bytes} byte")
    col2.metric("Memori CSR (float64 dan int32)", f"{csr_bytes} byte")
    st.latex(
        rf"\text{{CSR}}=({nnz}\times 8)+({nnz}\times 4)+({n + 1}\times 4)={csr_bytes}\ \text{{byte}}"
    )

else:
    st.header("Referensi")
    st.markdown(
        """
        1. C. K. Alexander and M. N. O. Sadiku, Fundamentals of Electric Circuits, 6th ed. New York, NY, USA: McGraw-Hill Education, 2017.
        2. H. Anton and C. Rorres, Elementary Linear Algebra, 11th ed. Hoboken, NJ, USA: Wiley, 2014.
        3. G. Strang, Introduction to Linear Algebra, 5th ed. Wellesley, MA, USA: Wellesley-Cambridge Press, 2016.
        4. D. C. Lay, S. R. Lay, and J. J. McDonald, Linear Algebra and Its Applications, 5th ed. Boston, MA, USA: Pearson, 2016.
        5. Y. Saad, Iterative Methods for Sparse Linear Systems, 2nd ed. Philadelphia, PA, USA: SIAM, 2003.
        """
    )
