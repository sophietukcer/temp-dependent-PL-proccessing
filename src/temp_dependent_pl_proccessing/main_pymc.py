from pathlib import Path
import logging
import logging.config
import arviz as az
import numpy as np
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

from temp_dependent_pl_proccessing.execute_pymc import run_pymc
import temp_dependent_pl_proccessing.visualisations_pymc as viz

import inspect
from temp_dependent_pl_proccessing.NUTS_sampler import DEFAULT_PRIORS

from temp_dependent_pl_proccessing.pl_physics import peak_profiles


# Physical parameters reported in the convergence summary and plots.
TARGET_PARAMS = [
    "e_ref", "a_te", "a_ep", "e0_0",
    "gamma_0", "gamma_ac", "gamma_lo", "e_lo",
    "eta", "sigma", "rel_err", "baseline",
]
# Quantities that ARE identified even from a single spectrum (used for health checks of 1-temperature runs).
DERIVED_PARAMS = ["e_centre", "fwhm", "area", "sigma", "rel_err", "baseline"]
# Parameters most prone to ridges/funnels; used for the divergence-highlighted pair plot.
PAIR_PARAMS = ["a_te", "a_ep", "gamma_0", "gamma_ac", "gamma_lo", "e_lo"]


def setup_logger(config_path: Union[str, Path] = "logger_config.py", log_level="INFO", log_file=None) -> logging.Logger:
    """
    Initializes logger configuration from an external config file.
    """
    config_file = Path(config_path)
    if config_file.exists():
        logging.config.fileConfig(config_file, disable_existing_loggers=False)
    else:
        # Basic fallback logger if config file is not at the exact path
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        logging.warning(f"Logger config file '{config_path}' not found. Using default basicConfig.")
    logger = logging.getLogger("pl_pymc_pipeline")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    if log_file is not None:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)

    return logger


def main(
        samples_dir: Union[str, Path],
        bckg_file: Union[str, Path],
        cal_file: Union[str, Path],
        absorption_peaks: List[float],
        output_dir: str = 'results_pymc',
        temperature_subset: Optional[Sequence[float]] = None,
        priors: Optional[Dict[str, Any]] = None,
        fit_baseline: bool = True,
        relative_noise: bool = True,
        lineshape: str = "pseudo_voigt",
        sampler_kwargs: Optional[Dict[str, Any]] = None,
         ):
    """ Runs the full PL inference pipeline.
    ------
    temperature_subset - fit only these temperatures (K), e.g. [100] to check the peak decomposition first.
    priors - overrides for NUTS_sampler.DEFAULT_PRIORS, e.g. {"e_ref_sigma": 12.0, "gamma_0_sigma_log": 0.3}.
    fit_baseline - fit a constant offset per spectrum (absorbs small background-subtraction errors).
    relative_noise - heteroscedastic noise (floor + relative term); False = one constant sigma per spectrum.
    lineshape - "pseudo_voigt" (per-peak Lorentzian fraction eta, default) or "gaussian".
    sampler_kwargs - forwarded to run_pymc (draws, tune, chains, target_accept, use_map_init, init_jitter, ...).
    """
    # Paths & Physical Settings
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(output_dir) / timestamp
    out_path.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("logging_config.ini", log_level="INFO", log_file=out_path / "pipeline.log")
    logger.info("Initializing PyMC Photoluminescence Sampling Pipeline")
    logger.info(f"Output directory created: {out_path.resolve()}")

    # Execute PyMC Sampling
    logger.info("Executing NUTS MCMC Sampling via run_pymc()...")
    logger.info(
        "Run config | peaks=%s | lineshape=%s | subset=%s | baseline=%s | rel_noise=%s | priors=%s | sampler=%s",
        absorption_peaks, lineshape, temperature_subset, fit_baseline, relative_noise,
        {**DEFAULT_PRIORS, **(priors or {})},
        {**{k: v.default for k, v in inspect.signature(run_pymc).parameters.items()
            if k in ("draws", "tune", "chains", "target_accept", "random_seed", "use_map_init", "init_jitter")},
         **(sampler_kwargs or {})},
    )
    try:
        result = run_pymc(
            samples_dir=samples_dir,
            background_path=bckg_file,
            calibration_path=cal_file,
            absorption_peaks=absorption_peaks,
            calibration_mode="multiply",
            temperature_subset=temperature_subset,
            priors=priors,
            fit_baseline=fit_baseline,
            relative_noise=relative_noise,
            lineshape=lineshape,
            **(sampler_kwargs or {}),
        )
        logger.info("MCMC Sampling completed successfully. ")
    except Exception as e:
        logger.error(f"Sampling failure: {str(e)}", exc_info=True)
        raise

    idata = result.idata
    series = result.processed_series

    # Export outputs (inference data + the exact spectra that were fitted)
    netcdf_path = out_path / "pl_inference_data.nc"
    idata.to_netcdf(netcdf_path)
    logger.info(f"Saved InferenceData to disk: {netcdf_path.resolve()}")

    spectra = {"temperatures": np.array([d["temperature"] for d in series], dtype=float),
               "norm_factor": float(series[0].get("norm_factor", 1.0))}
    for i, d in enumerate(series):
        spectra[f"energy_ev_{i}"] = np.asarray(d["energy_ev"])
        spectra[f"intensity_{i}"] = np.asarray(d["intensity"])
    np.savez(out_path / "fitted_spectra.npz", **spectra)

    ##################################################################
    import pandas as pd

    # Find index matching 75 K (or closest temperature)
    temps = spectra["temperatures"]
    # idx = int(np.argmin(np.abs(temps - 75.0)))
    idx = int(np.argmin(np.abs(temps - 294.0)))

    target_T = temps[idx]
    e_ev = spectra[f"energy_ev_{idx}"]
    e_col = e_ev[:, None] * 1e3  # (N, 1) in meV, matching your model
    y_obs = spectra[f"intensity_{idx}"]

    # Flatten (chain, draw) -> sample
    post = idata.posterior.stack(sample=("chain", "draw"))
    n_samples = post.sizes["sample"]

    # Subsample up to 500 draws for fast posterior predictive median evaluation
    rng = np.random.default_rng(42)
    draw_indices = rng.choice(n_samples, size=min(500, n_samples), replace=False)

    e_centre_draws = post["e_centre"].isel(spectrum=idx).values  # (peak, sample)
    fwhm_draws = post["fwhm"].isel(spectrum=idx).values          # (peak, sample)
    area_draws = post["area"].isel(spectrum=idx).values          # (peak, sample)
    has_eta = "eta" in post
    has_bg = "baseline" in post

    peak_curves = []
    bg_curves = []
    total_curves = []

    for s in draw_indices:
        eta_s = post["eta"].values[:, s] if has_eta else None
        profiles_s = peak_profiles(
            e_col,
            e_centre_draws[:, s],
            fwhm_draws[:, s],
            area_draws[:, s],
            np.exp,
            eta=eta_s,
        )  # shape: (N, n_peaks)

        bg_s = float(post["baseline"].isel(spectrum=idx).values[s]) if has_bg else 0.0
        total_s = np.sum(profiles_s, axis=1) + bg_s

        peak_curves.append(profiles_s)
        bg_curves.append(bg_s)
        total_curves.append(total_s)

    # Posterior predictive medians across draws
    peaks_med = np.median(peak_curves, axis=0)      # (N, n_peaks)
    total_med = np.median(total_curves, axis=0)     # (N,)
    bg_med = np.full_like(e_ev, np.median(bg_curves))

    export_cols = {
        "energy_ev": e_ev,
        "observed_intensity": y_obs,
        "total_fit": total_med,
        "background": bg_med,
    }
    for p in range(peaks_med.shape[1]):
        export_cols[f"peak_{p + 1}"] = peaks_med[:, p]

    pd.DataFrame(export_cols).to_csv(
        out_path / f"fitted_spectrum_{int(round(target_T))}K.csv",
        index=False,
    )

    # =========================================================================
    # NLLS vs. BAYESIAN COMPARISON CSV EXPORT (FOR ORIGINLAB)
    # =========================================================================
    from scipy.optimize import curve_fit

    n_peaks = len(absorption_peaks)
    use_eta = (lineshape == "pseudo_voigt")

    # 1. Define single-spectrum NLLS forward model matching pl_physics.py
    def nlls_single_spectrum(e_mev_flat, *theta):
        e_c = np.asarray(theta[0:n_peaks])
        fwhm_v = np.asarray(theta[n_peaks : 2 * n_peaks])
        area_v = np.asarray(theta[2 * n_peaks : 3 * n_peaks])
        offset = 3 * n_peaks
        eta_v = np.asarray(theta[offset : offset + n_peaks]) if use_eta else None
        if use_eta:
            offset += n_peaks
        bg_v = theta[offset] if fit_baseline else 0.0

        comps = peak_profiles(e_mev_flat[:, None], e_c, fwhm_v, area_v, np.exp, eta=eta_v)
        return np.sum(comps, axis=1) + bg_v

    # 2. Initialize NLLS from posterior medians & set physical bounds
    p0_e = np.median(e_centre_draws, axis=1)
    p0_fwhm = np.median(fwhm_draws, axis=1)
    p0_area = np.median(area_draws, axis=1)

    p0 = list(p0_e) + list(p0_fwhm) + list(p0_area)
    lb = list(p0_e - 25.0) + [1.0] * n_peaks + [0.0] * n_peaks
    ub = list(p0_e + 25.0) + [500.0] * n_peaks + [np.inf] * n_peaks

    if use_eta:
        p0_eta = np.median(post["eta"].values, axis=1)
        p0 += list(p0_eta)
        lb += [0.0] * n_peaks
        ub += [1.0] * n_peaks
    if fit_baseline:
        p0.append(float(np.median(bg_curves)))
        lb.append(-0.1)
        ub.append(0.1)

    # 3. Run NLLS fit & extract covariance uncertainties
    popt, pcov = curve_fit(
        nlls_single_spectrum,
        e_ev * 1e3,
        y_obs,
        p0=p0,
        bounds=(lb, ub),
        maxfev=20000,
    )
    perr = np.sqrt(np.diag(pcov))

    # 4. Export flattened Bayesian posterior draws (all chains x draws) for this spectrum
    bayes_cols = {}
    for p in range(n_peaks):
        bayes_cols[f"Bayes_E_centre_P{p+1}_meV"] = e_centre_draws[p, :]
        bayes_cols[f"Bayes_FWHM_P{p+1}_meV"] = fwhm_draws[p, :]
        bayes_cols[f"Bayes_Area_P{p+1}"] = area_draws[p, :]
        if use_eta:
            bayes_cols[f"Bayes_Eta_P{p+1}"] = post["eta"].values[p, :]

    pd.DataFrame(bayes_cols).to_csv(
        out_path / f"comparison_bayes_draws_{int(round(target_T))}K.csv",
        index=False,
    )

    # 5. Export NLLS point estimates & 1-sigma Hessian errors
    nlls_cols = {}
    for p in range(n_peaks):
        nlls_cols[f"NLLS_E_centre_P{p+1}_meV"] = [popt[p]]
        nlls_cols[f"NLLS_E_centre_P{p+1}_err"] = [perr[p]]
        nlls_cols[f"NLLS_FWHM_P{p+1}_meV"] = [popt[n_peaks + p]]
        nlls_cols[f"NLLS_FWHM_P{p+1}_err"] = [perr[n_peaks + p]]
        nlls_cols[f"NLLS_Area_P{p+1}"] = [popt[2 * n_peaks + p]]
        nlls_cols[f"NLLS_Area_P{p+1}_err"] = [perr[2 * n_peaks + p]]
        if use_eta:
            idx_eta = 3 * n_peaks + p
            nlls_cols[f"NLLS_Eta_P{p+1}"] = [popt[idx_eta]]
            nlls_cols[f"NLLS_Eta_P{p+1}_err"] = [perr[idx_eta]]

    pd.DataFrame(nlls_cols).to_csv(
        out_path / f"comparison_nlls_fit_{int(round(target_T))}K.csv",
        index=False,
    )
    logger.info(f"Exported NLLS vs. Bayesian comparison CSVs for {target_T:g} K.")
    ##############################################

    # Convergence & HMC Diagnostic Validation
    logger.info("Running MCMC convergence & sampler health checks...")

    num_divergent = int(idata.sample_stats.diverging.sum())
    if num_divergent > 0:
        logger.warning(
            f"Detected {num_divergent} divergent transitions! Inspect pair_plot.png (divergences highlighted), "
            "especially a_te vs a_ep and gamma_ac vs gamma_lo vs e_lo, and compare the prior predictive "
            "and MAP fit plots before simply raising target_accept."
        )
    else:
        logger.info("Zero divergent transitions detected (HMC geometry healthy).")

    target_params = [p for p in TARGET_PARAMS if p in idata.posterior]
    summary = az.summary(idata, var_names=target_params + [p for p in DERIVED_PARAMS[:3] if p in idata.posterior])

    if len(series) == 1:
        # One spectrum cannot identify a_te, a_ep, gamma_ac, gamma_lo, or e_lo separately
        # (they stay prior-driven / degenerate), so judge convergence on the quantities the data DO constrain.
        logger.info("Single-temperature run: convergence is judged on e_centre, fwhm, area, noise terms and baseline only.")
        check = summary.loc[[i for i in summary.index if i.split("[")[0] in DERIVED_PARAMS]]
    else:
        check = summary
    max_rhat = check["r_hat"].max()
    min_ess = check["ess_bulk"].min()

    logger.info(f"Convergence Summary — Max R-hat: {max_rhat:.4f} | Min ESS (bulk): {min_ess:.1f}")

    if max_rhat > 1.01:
        logger.warning(f"High R-hat detected ({max_rhat:.3f} > 1.01). Chains may not have converged.")
    if min_ess < 400:
        logger.warning(f"Low effective sample size ({min_ess:.1f} < 400). Consider increasing sample draws.")

    logger.debug(f"\nParameter Summary Table:\n{summary[['mean', 'sd', 'hdi_3%', 'hdi_97%', 'r_hat', 'ess_bulk']]}")
    summary.to_csv(out_path / "parameter_summary.csv")

    # Visualizations
    logger.info("Generating visualization plots...")

    # Prior predictive check: do prior draws look like plausible spectra?
    if hasattr(idata, "prior"):
        viz.plot_prior_predictive(series, idata, save_path=out_path / "prior_predictive.png")
    else:
        logger.warning("No prior predictive samples found in idata. Skipping prior predictive plot.")

    # MAP fit with components + residuals (structured residuals = model/data issue, not a sampler issue)
    if result.map_params is not None:
        viz.plot_spectral_fits(series, result.map_params, save_path=out_path / "map_fit.png")

    # Posterior fit: data, total, individual peaks, residuals, faint posterior draws
    viz.plot_spectral_fits(
        series,
        params=None,  # central curves = pointwise median of the draws' spectra (NOT the model at mean parameters)
        draws=viz.sample_param_draws(idata, num_draws=100),
        save_path=out_path / "posterior_fit.png",
    )

    # Physical trends vs temperature (relative shift, FWHM, area)
    viz.plot_temperature_trends(idata, series, save_path=out_path / "temperature_trends.png")

    # Trace Plot
    viz.plot_pymc_traces(idata=idata, var_names=target_params, save_path=out_path / "trace_plot.png")

    # Pair plot with divergences highlighted (restricted to Peak 1 for the per-peak parameters)
    viz.plot_pymc_corner(
        idata=idata,
        var_names=[p for p in PAIR_PARAMS if p in idata.posterior],
        coords={"peak": ["Peak 1"]},
        save_path=out_path / "pair_plot.png",
    )

    # NUTS Energy Diagnostic
    viz.plot_energy_diagnostics(idata=idata, save_path=out_path / "energy_diagnostic.png")

    # Posterior Distributions & HDIs
    viz.plot_parameter_posteriors(
        idata=idata,
        var_names=[v for v in ["e0_0", "a_te", "a_ep", "gamma_0", "gamma_ac", "gamma_lo", "e_lo", "eta"]
                   if v in idata.posterior],
        save_path=out_path / "posterior_hdi.png",
    )

    logger.info(f"Pipeline finished. All figures and outputs saved to '{out_path.resolve()}'.")
    return result


if __name__ == "__main__":
    SAMPLES_DIR = r"E:\My Drive\Data\temp dependent PL\26-10-13_ST072_FPEA_BA_n=4\26-10-14_ST072_15_BA_n=4\tests"
    BACKGROUND_FILE = Path(SAMPLES_DIR) / "bg_laser_on_0_4ns_480_766nm_50uW_294K_3rd_spot_3000gain_0.5s_100acc_2772t0_next_day.asc"
    CALIBRATION_FILE = Path(SAMPLES_DIR) / "iCCD_355_correction.csv"

    # Estimated peak centres (eV), ascending; the number of peaks follows this list.
    ABSORPTION_PEAKS = [1.730, 1.775, 1.937, 2.022]

    # Prior overrides (None = DEFAULT_PRIORS in NUTS_sampler.py).
    
    PRIORS = {
        "e_ref_sigma":        [6.0, 6.0, 8.0, 8.0],        # meV
        "e_ref_bound":        [15.0, 15.0, 20.0, 20.0],    # meV (disjoint intervals)
        "a_te_sigma":         [0.15, 0.15, 0.15, 0.15],    # meV/K (strictly > 0)
        "a_ep_sigma":         [35.0, 35.0, 35.0, 35.0],    # meV (strictly < 0)
        "gamma_0_median":     [60.0, 130.0, 78.0, 68.0],   # meV (FWHM near 0 K)
        "gamma_0_sigma_log":  0.2,
        "gamma_ac_median":    0.05,  "gamma_ac_sigma_log": 0.6,
        "gamma_lo_median":    [29, 44, 22, 10],  "gamma_lo_sigma_log": 0.6,
        "e_lo_median":        15.0,  "e_lo_sigma_log":     0.15,
        "area_weights":       [17.0, 135.0, 17.0, 5.3],    # relative area ratios from least-squares fit
        "area_sigma_log":     0.8,
        "baseline_sigma":     0.003,
    }

    # LINESHAPE = "pseudo_voigt"
    LINESHAPE = "gaussian"
    # NEXT TRY PSEUDO-VOIGT, AND SUBSETTING TEMPS TO AVOID PHASE TRANSITIONS

    # TEMPERATURE_SUBSET = [100, 125, 150, 175]
    TEMPERATURE_SUBSET = [200, 225, 250, 294]

    main(samples_dir=SAMPLES_DIR,
         bckg_file=BACKGROUND_FILE,
         cal_file=CALIBRATION_FILE,
         absorption_peaks=ABSORPTION_PEAKS,
         temperature_subset=TEMPERATURE_SUBSET,
         priors=PRIORS,
         fit_baseline=True,
         relative_noise=True,
         lineshape=LINESHAPE,
         )