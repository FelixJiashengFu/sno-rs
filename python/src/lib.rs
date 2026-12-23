//! `sno_rs._core` — PyO3 extension exposing `sno-core` to Python/NumPy.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sno_core::{
    calculate_energy as core_calculate_energy, calculate_mass as core_calculate_mass,
    calculate_momentum as core_calculate_momentum, evaluate_rollout_vs_pde_len,
    exact_sine_gordon_breather as core_sg_breather,
    exact_wave_mode_energy as core_exact_wave_energy, generate_dataset_parallel_len,
    generate_trajectory_dataset_parallel, maxwell_eb_from_ae as core_maxwell_eb_from_ae,
    random_initial_condition_len as core_random_ic_len, rollout_pde_len as core_rollout_pde_len,
    step_pde_len as core_step_pde_len, Activation, BoundaryCondition, Composition, Integrator,
    PdeKind, PointwiseMlp, SelfAdjointFnoBlock, ShearBlock, SnoFloat, SpectralMode,
    SymplecticOperator, U1EquivariantOperator, U1ShearBlock,
};

fn to_py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

fn parse_pde(
    pde_name: &str,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
) -> PyResult<PdeKind> {
    PdeKind::from_params(pde_name, c, mass_sq, cubic, focusing, alpha).map_err(to_py_err)
}

fn parse_bc(boundary: &str) -> PyResult<BoundaryCondition> {
    BoundaryCondition::from_str(boundary).map_err(to_py_err)
}

fn parse_integrator(integrator: &str) -> PyResult<Integrator> {
    Integrator::from_str(integrator).map_err(to_py_err)
}

fn parse_composition(comp: &str) -> PyResult<Composition> {
    Composition::from_str(comp).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (
    pde_name,
    num_samples,
    nx,
    dt,
    c = 0.05,
    mass_sq = 1.0,
    cubic = 1.0,
    focusing = false,
    alpha = 0.1,
    boundary = "dirichlet",
    integrator = "rk45",
    max_degree = 20,
    scale = 1.0,
    seed = 42,
    domain_len = 1.0
))]
#[allow(clippy::too_many_arguments)]
fn generate_dataset<'py>(
    py: Python<'py>,
    pde_name: &str,
    num_samples: usize,
    nx: usize,
    dt: f64,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
    boundary: &str,
    integrator: &str,
    max_degree: usize,
    scale: f64,
    seed: u64,
    domain_len: f64,
) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
    let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
    let bc = parse_bc(boundary)?;
    let integ = parse_integrator(integrator)?;

    let (inputs, targets) = py
        .detach(|| {
            generate_dataset_parallel_len(
                pde,
                bc,
                domain_len,
                integ,
                num_samples,
                nx,
                dt,
                max_degree,
                scale,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let in_arr = PyArray1::from_vec(py, inputs)
        .reshape([num_samples, 2, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let tgt_arr = PyArray1::from_vec(py, targets)
        .reshape([num_samples, 2, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((in_arr, tgt_arr))
}

#[pyfunction]
#[pyo3(signature = (
    pde_name,
    num_samples,
    rollout_k,
    nx,
    dt,
    c = 0.05,
    mass_sq = 1.0,
    cubic = 1.0,
    focusing = false,
    alpha = 0.1,
    boundary = "dirichlet",
    integrator = "yoshida4",
    max_degree = 20,
    scale = 1.0,
    seed = 42,
    domain_len = 1.0
))]
#[allow(clippy::too_many_arguments)]
fn generate_trajectory_dataset<'py>(
    py: Python<'py>,
    pde_name: &str,
    num_samples: usize,
    rollout_k: usize,
    nx: usize,
    dt: f64,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
    boundary: &str,
    integrator: &str,
    max_degree: usize,
    scale: f64,
    seed: u64,
    domain_len: f64,
) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray4<f32>>)> {
    let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
    let bc = parse_bc(boundary)?;
    let integ = parse_integrator(integrator)?;

    let (inputs, targets) = py
        .detach(|| {
            generate_trajectory_dataset_parallel(
                pde,
                bc,
                domain_len,
                integ,
                num_samples,
                rollout_k,
                nx,
                dt,
                max_degree,
                scale,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let in_arr = PyArray1::from_vec(py, inputs)
        .reshape([num_samples, 2, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let tgt_arr = PyArray1::from_vec(py, targets)
        .reshape([num_samples, rollout_k, 2, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((in_arr, tgt_arr))
}

#[pyfunction]
#[pyo3(signature = (
    pde_name,
    q,
    p,
    dt,
    c = 0.05,
    mass_sq = 1.0,
    cubic = 1.0,
    focusing = false,
    alpha = 0.1,
    boundary = "dirichlet",
    integrator = "rk45",
    domain_len = 1.0
))]
#[allow(clippy::too_many_arguments)]
fn step_pde<'py>(
    py: Python<'py>,
    pde_name: &str,
    q: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    dt: f64,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
    boundary: &str,
    integrator: &str,
    domain_len: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
    let bc = parse_bc(boundary)?;
    let integ = parse_integrator(integrator)?;
    let q_vec = q.as_slice()?.to_vec();
    let p_vec = p.as_slice()?.to_vec();

    let (qn, pn) = py
        .detach(|| core_step_pde_len(pde, bc, domain_len, dt, integ, &q_vec, &p_vec))
        .map_err(to_py_err)?;
    Ok((qn.into_pyarray(py), pn.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (
    pde_name,
    q0,
    p0,
    dt,
    steps,
    c = 0.05,
    mass_sq = 1.0,
    cubic = 1.0,
    focusing = false,
    alpha = 0.1,
    boundary = "dirichlet",
    integrator = "rk45",
    domain_len = 1.0
))]
#[allow(clippy::too_many_arguments)]
fn rollout_pde<'py>(
    py: Python<'py>,
    pde_name: &str,
    q0: PyReadonlyArray1<'py, f64>,
    p0: PyReadonlyArray1<'py, f64>,
    dt: f64,
    steps: usize,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
    boundary: &str,
    integrator: &str,
    domain_len: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
    let bc = parse_bc(boundary)?;
    let integ = parse_integrator(integrator)?;
    let q_vec = q0.as_slice()?.to_vec();
    let p_vec = p0.as_slice()?.to_vec();
    let nx = q_vec.len();

    let (qh, ph) = py
        .detach(|| core_rollout_pde_len(pde, bc, domain_len, dt, integ, &q_vec, &p_vec, steps))
        .map_err(to_py_err)?;

    let q_arr = PyArray1::from_vec(py, qh)
        .reshape([steps + 1, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p_arr = PyArray1::from_vec(py, ph)
        .reshape([steps + 1, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((q_arr, p_arr))
}

#[pyfunction]
#[pyo3(signature = (
    pde_name,
    q,
    p,
    dx,
    c = 0.05,
    mass_sq = 1.0,
    cubic = 1.0,
    focusing = false,
    alpha = 0.1,
    boundary = "dirichlet"
))]
#[allow(clippy::too_many_arguments)]
fn calculate_energy<'py>(
    pde_name: &str,
    q: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    dx: f64,
    c: f64,
    mass_sq: f64,
    cubic: f64,
    focusing: bool,
    alpha: f64,
    boundary: &str,
) -> PyResult<f64> {
    let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
    let bc = parse_bc(boundary)?;
    core_calculate_energy(pde, bc, q.as_slice()?, p.as_slice()?, dx).map_err(to_py_err)
}

#[pyfunction]
fn calculate_mass<'py>(
    q: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    dx: f64,
) -> PyResult<f64> {
    core_calculate_mass(q.as_slice()?, p.as_slice()?, dx).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (q, p, dx, boundary = "periodic"))]
fn calculate_momentum<'py>(
    q: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    dx: f64,
    boundary: &str,
) -> PyResult<f64> {
    let bc = parse_bc(boundary)?;
    core_calculate_momentum(q.as_slice()?, p.as_slice()?, dx, bc).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (x, t, c = 1.0, mass = 1.0, omega = 0.6, x0 = 0.0))]
fn exact_sine_gordon_breather<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    t: f64,
    c: f64,
    mass: f64,
    omega: f64,
    x0: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (q, p) = core_sg_breather(x.as_slice()?, t, c, mass, omega, x0).map_err(to_py_err)?;
    Ok((q.into_pyarray(py), p.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (k, c, nx, boundary = "dirichlet", domain_len = 1.0))]
fn exact_wave_mode_energy(
    k: usize,
    c: f64,
    nx: usize,
    boundary: &str,
    domain_len: f64,
) -> PyResult<f64> {
    let bc = parse_bc(boundary)?;
    core_exact_wave_energy(k, c, nx, bc, domain_len).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (a, e, dx, c = 1.0, boundary = "dirichlet"))]
fn maxwell_eb_from_ae<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    e: PyReadonlyArray1<'py, f64>,
    dx: f64,
    c: f64,
    boundary: &str,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let bc = parse_bc(boundary)?;
    let (e_out, b_out) = core_maxwell_eb_from_ae(a.as_slice()?, e.as_slice()?, dx, c, bc);
    Ok((e_out.into_pyarray(py), b_out.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (nx, max_degree = 20, boundary = "dirichlet", scale = 1.0, seed = 0, domain_len = 1.0))]
fn random_initial_condition<'py>(
    py: Python<'py>,
    nx: usize,
    max_degree: usize,
    boundary: &str,
    scale: f64,
    seed: u64,
    domain_len: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bc = parse_bc(boundary)?;
    let (q, p) = core_random_ic_len(nx, max_degree, bc, domain_len, scale, seed).map_err(to_py_err)?;
    let mut stacked = Vec::with_capacity(2 * nx);
    stacked.extend_from_slice(&q);
    stacked.extend_from_slice(&p);
    PyArray1::from_vec(py, stacked)
        .reshape([2, nx])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn extract_vec_1d<T>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>>
where
    T: SnoFloat + numpy::Element,
{
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<f64>>() {
        return Ok(arr.as_slice()?.iter().map(|&v| T::from_f64_val(v)).collect());
    }
    let arr: PyReadonlyArray1<f32> = obj.extract()?;
    Ok(arr.as_slice()?.iter().map(|&v| T::from_f64_val(v as f64)).collect())
}

fn extract_vec_2d<T>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>>
where
    T: SnoFloat + numpy::Element,
{
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<f64>>() {
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("2D array must be C-contiguous"))?;
        return Ok(slice.iter().map(|&v| T::from_f64_val(v)).collect());
    }
    let arr: PyReadonlyArray2<f32> = obj.extract()?;
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("2D array must be C-contiguous float32/float64"))?;
    Ok(slice.iter().map(|&v| T::from_f64_val(v as f64)).collect())
}

fn extract_vec_3d<T>(obj: &Bound<'_, PyAny>) -> PyResult<Vec<T>>
where
    T: SnoFloat + numpy::Element,
{
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<f64>>() {
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("3D array must be C-contiguous"))?;
        return Ok(slice.iter().map(|&v| T::from_f64_val(v)).collect());
    }
    let arr: PyReadonlyArray3<f32> = obj.extract()?;
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("3D array must be C-contiguous float32/float64"))?;
    Ok(slice.iter().map(|&v| T::from_f64_val(v as f64)).collect())
}

fn build_safno_from_dict<T>(
    dict: &Bound<'_, PyDict>,
    nx: usize,
    mode: SpectralMode,
) -> PyResult<SelfAdjointFnoBlock<T>>
where
    T: SnoFloat + numpy::Element,
{
    let n_modes: usize = dict
        .get_item("modes")?
        .ok_or_else(|| PyValueError::new_err("Missing 'modes'"))?
        .extract()?;
    let width: usize = dict
        .get_item("width")?
        .ok_or_else(|| PyValueError::new_err("Missing 'width'"))?
        .extract()?;
    let n_layers: usize = dict
        .get_item("n_layers")?
        .ok_or_else(|| PyValueError::new_err("Missing 'n_layers'"))?
        .extract()?;

    let p_proj = extract_vec_1d::<T>(
        &dict
            .get_item("p_proj")?
            .ok_or_else(|| PyValueError::new_err("Missing 'p_proj'"))?,
    )?;

    let w_free_list: Bound<'_, PyList> = dict
        .get_item("w_free")?
        .ok_or_else(|| PyValueError::new_err("Missing 'w_free'"))?
        .cast_into()?;
    let r_free_re_list: Bound<'_, PyList> = dict
        .get_item("r_free_re")?
        .ok_or_else(|| PyValueError::new_err("Missing 'r_free_re'"))?
        .cast_into()?;
    let r_free_im_list: Bound<'_, PyList> = dict
        .get_item("r_free_im")?
        .ok_or_else(|| PyValueError::new_err("Missing 'r_free_im'"))?
        .cast_into()?;

    let mut w_free = Vec::with_capacity(w_free_list.len());
    for item in w_free_list.iter() {
        w_free.push(extract_vec_2d::<T>(&item)?);
    }
    let mut r_free_re = Vec::with_capacity(r_free_re_list.len());
    for item in r_free_re_list.iter() {
        r_free_re.push(extract_vec_3d::<T>(&item)?);
    }
    let mut r_free_im = Vec::with_capacity(r_free_im_list.len());
    for item in r_free_im_list.iter() {
        r_free_im.push(extract_vec_3d::<T>(&item)?);
    }

    let w_mid_raw = match dict.get_item("w_mid_raw")? {
        Some(item) if !item.is_none() => Some(extract_vec_2d::<T>(&item)?),
        _ => None,
    };
    let r_mid_re = match dict.get_item("r_mid_re")? {
        Some(item) if !item.is_none() => Some(extract_vec_3d::<T>(&item)?),
        _ => None,
    };
    let r_mid_im = match dict.get_item("r_mid_im")? {
        Some(item) if !item.is_none() => Some(extract_vec_3d::<T>(&item)?),
        _ => None,
    };

    SelfAdjointFnoBlock::from_free_params(
        nx,
        n_modes,
        width,
        n_layers,
        mode,
        p_proj,
        &w_free,
        &r_free_re,
        &r_free_im,
        w_mid_raw.as_deref(),
        r_mid_re.as_deref(),
        r_mid_im.as_deref(),
    )
    .map_err(to_py_err)
}

fn build_mlp_from_dict<T>(dict: &Bound<'_, PyDict>) -> PyResult<PointwiseMlp<T>>
where
    T: SnoFloat + numpy::Element,
{
    let act_str: String = dict
        .get_item("activation")?
        .ok_or_else(|| PyValueError::new_err("Missing 'activation'"))?
        .extract()?;
    let act = Activation::from_str(&act_str).map_err(to_py_err)?;
    let layers_list: Bound<'_, PyList> = dict
        .get_item("layers")?
        .ok_or_else(|| PyValueError::new_err("Missing 'layers'"))?
        .cast_into()?;

    let mut layers = Vec::with_capacity(layers_list.len());
    for item in layers_list.iter() {
        let pair: Bound<'_, PyList> = item.cast_into()?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err("Each MLP layer must be [weight, bias]"));
        }
        let w_obj = pair.get_item(0)?;
        let (oc, ic, w) = if let Ok(w64) = w_obj.extract::<PyReadonlyArray2<f64>>() {
            let s = w64.shape();
            let vec: Vec<T> = w64
                .as_slice()
                .map_err(|_| PyValueError::new_err("MLP weight must be C-contiguous"))?
                .iter()
                .map(|&v| T::from_f64_val(v))
                .collect();
            (s[0], s[1], vec)
        } else {
            let w32: PyReadonlyArray2<f32> = w_obj.extract()?;
            let s = w32.shape();
            let vec: Vec<T> = w32
                .as_slice()
                .map_err(|_| PyValueError::new_err("MLP weight must be C-contiguous"))?
                .iter()
                .map(|&v| T::from_f64_val(v as f64))
                .collect();
            (s[0], s[1], vec)
        };
        let b = extract_vec_1d::<T>(&pair.get_item(1)?)?;
        layers.push((ic, oc, w, b));
    }
    PointwiseMlp::new(act, layers).map_err(to_py_err)
}

fn build_sno_operator<T>(config: &Bound<'_, PyDict>) -> PyResult<(SymplecticOperator<T>, String)>
where
    T: SnoFloat + numpy::Element,
{
    let nx: usize = config
        .get_item("nx")?
        .ok_or_else(|| PyValueError::new_err("Missing 'nx'"))?
        .extract()?;
    let boundary: String = config
        .get_item("boundary")?
        .ok_or_else(|| PyValueError::new_err("Missing 'boundary'"))?
        .extract()?;
    let mode = SpectralMode::from_boundary_str(&boundary).map_err(to_py_err)?;
    let zero_endpoints = mode == SpectralMode::DirichletDst;
    let composition = match config.get_item("composition")? {
        Some(item) if !item.is_none() => parse_composition(&item.extract::<String>()?)?,
        _ => Composition::Sequential,
    };

    let blocks_list: Bound<'_, PyList> = config
        .get_item("blocks")?
        .ok_or_else(|| PyValueError::new_err("Missing 'blocks'"))?
        .cast_into()?;

    let mut blocks = Vec::with_capacity(blocks_list.len());
    for item in blocks_list.iter() {
        let bdict: Bound<'_, PyDict> = item.cast_into()?;
        let updates_q: bool = bdict
            .get_item("updates_q")?
            .ok_or_else(|| PyValueError::new_err("Missing 'updates_q'"))?
            .extract()?;
        let dt_scale_f64: f64 = bdict
            .get_item("dt_scale")?
            .ok_or_else(|| PyValueError::new_err("Missing 'dt_scale'"))?
            .extract()?;
        let fno_dict: Bound<'_, PyDict> = bdict
            .get_item("fno")?
            .ok_or_else(|| PyValueError::new_err("Missing 'fno'"))?
            .cast_into()?;
        let fno = build_safno_from_dict::<T>(&fno_dict, nx, mode)?;

        let mlp_dict: Bound<'_, PyDict> = bdict
            .get_item("mlp")?
            .ok_or_else(|| PyValueError::new_err("Missing 'mlp'"))?
            .cast_into()?;
        let mlp = build_mlp_from_dict::<T>(&mlp_dict)?;

        let linear_fno = match bdict.get_item("linear_fno")? {
            Some(lf) if !lf.is_none() => {
                let lf_dict: Bound<'_, PyDict> = lf.cast_into()?;
                Some(build_safno_from_dict::<T>(&lf_dict, nx, mode)?)
            }
            _ => None,
        };

        blocks.push(ShearBlock {
            updates_q,
            dt_scale: T::from_f64_val(dt_scale_f64),
            fno,
            mlp,
            linear_fno,
        });
    }

    let op = SymplecticOperator::with_composition(nx, zero_endpoints, composition, blocks)
        .map_err(to_py_err)?;
    Ok((op, boundary))
}

fn spectrum_to_py<'py, T: SnoFloat>(
    py: Python<'py>,
    op: &SymplecticOperator<T>,
) -> PyResult<Bound<'py, PyList>> {
    let items = PyList::empty(py);
    for s in op.folded_spectrum() {
        let d = PyDict::new(py);
        d.set_item("block_index", s.block_index)?;
        d.set_item("role", s.role)?;
        d.set_item("lambda_hi", s.lambda_hi)?;
        d.set_item("lambda_modes", s.lambda_modes.into_pyarray(py))?;
        d.set_item("uses_fast_dst", s.uses_fast_dst)?;
        items.append(d)?;
    }
    Ok(items)
}

fn build_u1_operator<T>(config: &Bound<'_, PyDict>) -> PyResult<(U1EquivariantOperator<T>, String)>
where
    T: SnoFloat + numpy::Element,
{
    let nx: usize = config
        .get_item("nx")?
        .ok_or_else(|| PyValueError::new_err("Missing 'nx'"))?
        .extract()?;
    let boundary: String = config
        .get_item("boundary")?
        .ok_or_else(|| PyValueError::new_err("Missing 'boundary'"))?
        .extract()?;
    let mode = SpectralMode::from_boundary_str(&boundary).map_err(to_py_err)?;
    let zero_endpoints = mode == SpectralMode::DirichletDst;
    let composition = match config.get_item("composition")? {
        Some(item) if !item.is_none() => parse_composition(&item.extract::<String>()?)?,
        _ => Composition::Strang,
    };

    let blocks_list: Bound<'_, PyList> = config
        .get_item("blocks")?
        .ok_or_else(|| PyValueError::new_err("Missing 'blocks'"))?
        .cast_into()?;

    let mut blocks = Vec::with_capacity(blocks_list.len());
    for item in blocks_list.iter() {
        let bdict: Bound<'_, PyDict> = item.cast_into()?;
        let dt_scale: f64 = bdict
            .get_item("dt_scale")?
            .ok_or_else(|| PyValueError::new_err("Missing 'dt_scale'"))?
            .extract()?;
        let disp_dict: Bound<'_, PyDict> = bdict
            .get_item("dispersion")?
            .ok_or_else(|| PyValueError::new_err("Missing 'dispersion'"))?
            .cast_into()?;
        let dispersion = build_safno_from_dict::<T>(&disp_dict, nx, mode)?;
        let mlp_dict: Bound<'_, PyDict> = bdict
            .get_item("potential_mlp")?
            .ok_or_else(|| PyValueError::new_err("Missing 'potential_mlp'"))?
            .cast_into()?;
        let potential_mlp = build_mlp_from_dict::<T>(&mlp_dict)?;
        blocks.push(U1ShearBlock {
            dt_scale,
            dispersion,
            potential_mlp,
        });
    }

    let op = U1EquivariantOperator::new(nx, zero_endpoints, composition, blocks).map_err(to_py_err)?;
    Ok((op, boundary))
}

macro_rules! impl_sno_engine {
    ($name:ident, $float:ty, $dtype_str:expr $(, $($extra:tt)*)?) => {
        #[pyclass]
        pub struct $name {
            op: SymplecticOperator<$float>,
            boundary: String,
        }

        #[pymethods]
        impl $name {
            #[new]
            fn new(config: &Bound<'_, PyDict>) -> PyResult<Self> {
                let (op, boundary) = build_sno_operator::<$float>(config)?;
                Ok(Self { op, boundary })
            }

            #[getter]
            fn nx(&self) -> usize {
                self.op.nx
            }

            #[getter]
            fn boundary(&self) -> &str {
                &self.boundary
            }

            #[getter]
            fn composition(&self) -> &str {
                self.op.composition.as_str()
            }

            #[getter]
            fn num_blocks(&self) -> usize {
                self.op.blocks.len()
            }

            fn folded_spectrum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                spectrum_to_py(py, &self.op)
            }

            fn forward<'py>(
                &self,
                py: Python<'py>,
                u: &Bound<'py, PyAny>,
            ) -> PyResult<Bound<'py, PyAny>> {
                self.apply_batch(py, u, false)
            }

            fn inverse<'py>(
                &self,
                py: Python<'py>,
                u: &Bound<'py, PyAny>,
            ) -> PyResult<Bound<'py, PyAny>> {
                self.apply_batch(py, u, true)
            }

            #[pyo3(signature = (u0, steps, record_steps = None))]
            fn rollout<'py>(
                &self,
                py: Python<'py>,
                u0: &Bound<'py, PyAny>,
                steps: usize,
                record_steps: Option<Vec<usize>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let rec: Vec<usize> = record_steps.unwrap_or_else(|| (0..=steps).collect());
                let n_rec = rec.len();

                if let Ok(arr3) = u0.extract::<PyReadonlyArray3<$float>>() {
                    let shape = arr3.shape();
                    let (b, c, nx) = (shape[0], shape[1], shape[2]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err(format!(
                            "Expected shape (B, 2, {}), got ({b}, {c}, {nx})",
                            self.op.nx
                        )));
                    }
                    let flat = arr3
                        .as_slice()
                        .map_err(|_| {
                            PyValueError::new_err(concat!(
                                "Array must be C-contiguous ",
                                $dtype_str
                            ))
                        })?
                        .to_vec();
                    let out = py
                        .detach(|| self.op.rollout_batch(&flat, steps, &rec))
                        .map_err(to_py_err)?;
                    let out_arr: Bound<'py, PyArray4<$float>> = PyArray1::from_vec(py, out)
                        .reshape([b, n_rec, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    Ok(out_arr.into_any())
                } else if let Ok(arr2) = u0.extract::<PyReadonlyArray2<$float>>() {
                    let shape = arr2.shape();
                    let (c, nx) = (shape[0], shape[1]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err(format!(
                            "Expected shape (2, {}), got ({c}, {nx})",
                            self.op.nx
                        )));
                    }
                    let flat = arr2
                        .as_slice()
                        .map_err(|_| {
                            PyValueError::new_err(concat!(
                                "Array must be C-contiguous ",
                                $dtype_str
                            ))
                        })?
                        .to_vec();
                    let out = py
                        .detach(|| self.op.rollout_batch(&flat, steps, &rec))
                        .map_err(to_py_err)?;
                    let out_arr: Bound<'py, PyArray3<$float>> = PyArray1::from_vec(py, out)
                        .reshape([n_rec, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    Ok(out_arr.into_any())
                } else {
                    Err(PyValueError::new_err(concat!(
                        "Expected C-contiguous ",
                        $dtype_str,
                        " array of shape (B, 2, nx) or (2, nx)"
                    )))
                }
            }

            fn __repr__(&self) -> String {
                format!(
                    "{}(nx={}, boundary='{}', composition='{}', blocks={})",
                    stringify!($name),
                    self.op.nx,
                    self.boundary,
                    self.op.composition.as_str(),
                    self.op.blocks.len()
                )
            }

            $($($extra)*)?
        }

        impl $name {
            fn apply_batch<'py>(
                &self,
                py: Python<'py>,
                u: &Bound<'py, PyAny>,
                invert: bool,
            ) -> PyResult<Bound<'py, PyAny>> {
                if let Ok(arr3) = u.extract::<PyReadonlyArray3<$float>>() {
                    let shape = arr3.shape();
                    let (b, c, nx) = (shape[0], shape[1], shape[2]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err(format!(
                            "Expected shape (B, 2, {}), got ({b}, {c}, {nx})",
                            self.op.nx
                        )));
                    }
                    let flat = arr3
                        .as_slice()
                        .map_err(|_| {
                            PyValueError::new_err(concat!(
                                "Array must be C-contiguous ",
                                $dtype_str
                            ))
                        })?
                        .to_vec();
                    let out = py
                        .detach(|| {
                            if invert {
                                self.op.inverse_batch(&flat)
                            } else {
                                self.op.forward_batch(&flat)
                            }
                        })
                        .map_err(to_py_err)?;
                    let out_arr = PyArray1::from_vec(py, out)
                        .reshape([b, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    Ok(out_arr.into_any())
                } else if let Ok(arr2) = u.extract::<PyReadonlyArray2<$float>>() {
                    let shape = arr2.shape();
                    let (c, nx) = (shape[0], shape[1]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err(format!(
                            "Expected shape (2, {}), got ({c}, {nx})",
                            self.op.nx
                        )));
                    }
                    let flat = arr2
                        .as_slice()
                        .map_err(|_| {
                            PyValueError::new_err(concat!(
                                "Array must be C-contiguous ",
                                $dtype_str
                            ))
                        })?
                        .to_vec();
                    let out = py
                        .detach(|| {
                            if invert {
                                self.op.inverse_batch(&flat)
                            } else {
                                self.op.forward_batch(&flat)
                            }
                        })
                        .map_err(to_py_err)?;
                    let out_arr = PyArray1::from_vec(py, out)
                        .reshape([2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                    Ok(out_arr.into_any())
                } else {
                    Err(PyValueError::new_err(concat!(
                        "Expected C-contiguous ",
                        $dtype_str,
                        " array of shape (B, 2, nx) or (2, nx)"
                    )))
                }
            }
        }
    };
}

impl_sno_engine!(
    RustSNOEngine,
    f32,
    "float32",
    /// Parallel rollout benchmark & error evaluation against exact Rust PDE solver.
    #[pyo3(signature = (
        pde_name,
        u0_batch,
        dt,
        eval_steps,
        c = 0.05,
        mass_sq = 1.0,
        cubic = 1.0,
        focusing = false,
        alpha = 0.1,
        boundary = "dirichlet",
        integrator = "rk45",
        domain_len = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn evaluate_against_pde<'py>(
        &self,
        py: Python<'py>,
        pde_name: &str,
        u0_batch: PyReadonlyArray3<'py, f32>,
        dt: f64,
        eval_steps: Vec<usize>,
        c: f64,
        mass_sq: f64,
        cubic: f64,
        focusing: bool,
        alpha: f64,
        boundary: &str,
        integrator: &str,
        domain_len: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let shape = u0_batch.shape();
        let (n_trials, channels, nx) = (shape[0], shape[1], shape[2]);
        if channels != 2 || nx != self.op.nx {
            return Err(PyValueError::new_err(format!(
                "Expected u0_batch shape (N, 2, {}), got ({n_trials}, {channels}, {nx})",
                self.op.nx
            )));
        }
        let pde = parse_pde(pde_name, c, mass_sq, cubic, focusing, alpha)?;
        let bc = parse_bc(boundary)?;
        let integ = parse_integrator(integrator)?;
        let flat = u0_batch
            .as_slice()
            .map_err(|_| PyValueError::new_err("u0_batch must be C-contiguous float32"))?
            .to_vec();

        let report = py
            .detach(|| {
                evaluate_rollout_vs_pde_len(
                    &self.op,
                    pde,
                    bc,
                    domain_len,
                    integ,
                    &flat,
                    dt,
                    &eval_steps,
                )
            })
            .map_err(to_py_err)?;

        let n_eval = report.eval_steps.len();
        let l2_arr = PyArray1::from_vec(py, report.l2_errors)
            .reshape([n_trials, n_eval])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let erel_arr = PyArray1::from_vec(py, report.energy_rel_errors)
            .reshape([n_trials, n_eval])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let eabs_arr = PyArray1::from_vec(py, report.energy_abs_errors)
            .reshape([n_trials, n_eval])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mrel_arr = PyArray1::from_vec(py, report.mass_rel_errors)
            .reshape([n_trials, n_eval])
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let d = PyDict::new(py);
        d.set_item("eval_steps", report.eval_steps)?;
        d.set_item("l2_errors", l2_arr)?;
        d.set_item("energy_rel_errors", erel_arr)?;
        d.set_item("energy_abs_errors", eabs_arr)?;
        d.set_item("mass_rel_errors", mrel_arr)?;
        Ok(d)
    }
);
impl_sno_engine!(RustSNOEngineF64, f64, "float64");

macro_rules! impl_u1_engine {
    ($name:ident, $float:ty, $dtype_str:expr) => {
        #[pyclass]
        pub struct $name {
            op: U1EquivariantOperator<$float>,
            boundary: String,
        }

        #[pymethods]
        impl $name {
            #[new]
            fn new(config: &Bound<'_, PyDict>) -> PyResult<Self> {
                let (op, boundary) = build_u1_operator::<$float>(config)?;
                Ok(Self { op, boundary })
            }

            #[getter]
            fn nx(&self) -> usize {
                self.op.nx
            }

            #[getter]
            fn boundary(&self) -> &str {
                &self.boundary
            }

            #[getter]
            fn composition(&self) -> &str {
                self.op.composition.as_str()
            }

            fn forward<'py>(
                &self,
                py: Python<'py>,
                u: &Bound<'py, PyAny>,
            ) -> PyResult<Bound<'py, PyAny>> {
                if let Ok(arr3) = u.extract::<PyReadonlyArray3<$float>>() {
                    let shape = arr3.shape();
                    let (b, c, nx) = (shape[0], shape[1], shape[2]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err("Shape mismatch"));
                    }
                    let flat = arr3
                        .as_slice()
                        .map_err(|_| PyValueError::new_err("Must be C-contiguous"))?
                        .to_vec();
                    let out = py.detach(|| self.op.forward_batch(&flat)).map_err(to_py_err)?;
                    Ok(PyArray1::from_vec(py, out)
                        .reshape([b, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_any())
                } else if let Ok(arr2) = u.extract::<PyReadonlyArray2<$float>>() {
                    let shape = arr2.shape();
                    let (c, nx) = (shape[0], shape[1]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err("Shape mismatch"));
                    }
                    let flat = arr2
                        .as_slice()
                        .map_err(|_| PyValueError::new_err("Must be C-contiguous"))?
                        .to_vec();
                    let out = py.detach(|| self.op.forward_batch(&flat)).map_err(to_py_err)?;
                    Ok(PyArray1::from_vec(py, out)
                        .reshape([2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_any())
                } else {
                    Err(PyValueError::new_err(concat!(
                        "Expected C-contiguous ",
                        $dtype_str,
                        " array"
                    )))
                }
            }

            #[pyo3(signature = (u0, steps, record_steps = None))]
            fn rollout<'py>(
                &self,
                py: Python<'py>,
                u0: &Bound<'py, PyAny>,
                steps: usize,
                record_steps: Option<Vec<usize>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let rec: Vec<usize> = record_steps.unwrap_or_else(|| (0..=steps).collect());
                let n_rec = rec.len();
                if let Ok(arr3) = u0.extract::<PyReadonlyArray3<$float>>() {
                    let shape = arr3.shape();
                    let (b, c, nx) = (shape[0], shape[1], shape[2]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err("Shape mismatch"));
                    }
                    let flat = arr3
                        .as_slice()
                        .map_err(|_| PyValueError::new_err("Must be C-contiguous"))?
                        .to_vec();
                    let out = py
                        .detach(|| self.op.rollout_batch(&flat, steps, &rec))
                        .map_err(to_py_err)?;
                    Ok(PyArray1::from_vec(py, out)
                        .reshape([b, n_rec, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_any())
                } else if let Ok(arr2) = u0.extract::<PyReadonlyArray2<$float>>() {
                    let shape = arr2.shape();
                    let (c, nx) = (shape[0], shape[1]);
                    if c != 2 || nx != self.op.nx {
                        return Err(PyValueError::new_err("Shape mismatch"));
                    }
                    let flat = arr2
                        .as_slice()
                        .map_err(|_| PyValueError::new_err("Must be C-contiguous"))?
                        .to_vec();
                    let out = py
                        .detach(|| self.op.rollout_batch(&flat, steps, &rec))
                        .map_err(to_py_err)?;
                    Ok(PyArray1::from_vec(py, out)
                        .reshape([n_rec, 2, nx])
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_any())
                } else {
                    Err(PyValueError::new_err(concat!(
                        "Expected C-contiguous ",
                        $dtype_str,
                        " array"
                    )))
                }
            }
        }
    };
}

impl_u1_engine!(RustU1SNOEngine, f32, "float32");
impl_u1_engine!(RustU1SNOEngineF64, f64, "float64");

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(generate_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(generate_trajectory_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(step_pde, m)?)?;
    m.add_function(wrap_pyfunction!(rollout_pde, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_energy, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_mass, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_momentum, m)?)?;
    m.add_function(wrap_pyfunction!(exact_sine_gordon_breather, m)?)?;
    m.add_function(wrap_pyfunction!(exact_wave_mode_energy, m)?)?;
    m.add_function(wrap_pyfunction!(maxwell_eb_from_ae, m)?)?;
    m.add_function(wrap_pyfunction!(random_initial_condition, m)?)?;
    m.add_class::<RustSNOEngine>()?;
    m.add_class::<RustSNOEngineF64>()?;
    m.add_class::<RustU1SNOEngine>()?;
    m.add_class::<RustU1SNOEngineF64>()?;
    Ok(())
}
