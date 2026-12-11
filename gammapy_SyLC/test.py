import numpy as np
import astropy.units as u
from astropy.time import Time
import pytest
from scipy.optimize import OptimizeResult

# Import all the necessary functions from SyLC
from gammapy_SyLC import (
    TimmerKonig_lightcurve_simulator,
    ModifiedTimmerKonig_lightcurve_simulator,
    Emmanoulopoulos_lightcurve_simulator,
    psd_fit,
    pdf_fit,
    lightcurve_psd_envelope,
    pl,
    lognormal,
    simulate_flux_points,
    from_flux_points,
)

# Check if gammapy is available, and skip tests if it's not
try:
    from gammapy.estimators import FluxPoints
    from gammapy.maps import MapAxis, RegionGeom
    GAMMAPY_AVAILABLE = True
except ImportError:
    GAMMAPY_AVAILABLE = False


# --- Pytest Fixtures for reusable test data ---

@pytest.fixture(scope="module")
def common_params():
    """Provides a common set of parameters for simulations."""
    return {
        "psd_model": pl,
        "psd_params": {"index": -1.},
        "pdf_model": lognormal,
        "pdf_params": {"s": 0.5},
        "mean": 1.2,
        "std": 0.6,
    }

@pytest.fixture(scope="module")
def even_obs_times():
    """Provides a set of evenly sampled observation times."""
    return np.arange(100) * 7 * u.d

@pytest.fixture(scope="module")
def uneven_obs_times():
    """Provides a set of unevenly sampled observation times."""
    random_times = np.sort(np.random.uniform(0, 700, 100))
    return random_times * u.d

@pytest.fixture(scope="module")
def flux_points_object(even_obs_times):
    """Provides a gammapy FluxPoints object for testing compatibility."""
    if not GAMMAPY_AVAILABLE:
        return None
    from gammapy.maps import TimeMapAxis, RegionNDMap
    from gammapy.modeling.models import SkyModel, PowerLawSpectralModel

    t_ref = Time("2020-01-01")
    edges = np.append(even_obs_times.value, even_obs_times.value[-1] + 7) * u.d
    time_axis = TimeMapAxis(edges[:-1], edges[1:], reference_time=t_ref, name="time")
    energy_axis = MapAxis.from_energy_bounds("1 TeV", "10 TeV", nbin=1)
    geom = RegionGeom.create(region=None, axes=[energy_axis, time_axis])

    rng = np.random.RandomState(0)
    maps = {
        "norm": RegionNDMap.from_geom(geom, data=rng.randn(100, 1).reshape(geom.data_shape)),
        "norm_err": RegionNDMap.from_geom(geom, data=(rng.rand(100, 1) * 0.1).reshape(geom.data_shape)),
    }
    return FluxPoints.from_maps(
        maps, sed_type="likelihood", reference_model=SkyModel(spectral_model=PowerLawSpectralModel())
    )


@pytest.fixture(scope="module")
def gammapy_setup():
    """Minimal but complete set of analytic IRFs and observation parameters."""
    if not GAMMAPY_AVAILABLE:
        return None
    from astropy.coordinates import SkyCoord
    from gammapy.irf import EffectiveAreaTable2D, EnergyDispersion2D, Background2D
    from gammapy.modeling.models import PowerLawSpectralModel
    from gammapy.data import observatory_locations

    e_true = MapAxis.from_energy_bounds("0.05 TeV", "150 TeV", nbin=30, name="energy_true")
    e_reco = MapAxis.from_energy_bounds("0.05 TeV", "150 TeV", nbin=30, name="energy")
    offset = MapAxis.from_bounds(0, 6, nbin=6, unit="deg", name="offset")
    migra = MapAxis.from_bounds(0.2, 5, nbin=50, node_type="edges", name="migra")
    irfs = {
        "aeff": EffectiveAreaTable2D(axes=[e_true, offset], data=np.full((30, 6), 1e5), unit="m2"),
        "edisp": EnergyDispersion2D.from_gauss(
            energy_axis_true=e_true, migra_axis=migra, offset_axis=offset, sigma=0.1, bias=0
        ),
        "bkg": Background2D(axes=[e_reco, offset], data=np.full((30, 6), 1e-6), unit="s-1 MeV-1 sr-1"),
    }
    return dict(
        obs_starts=np.arange(5) * u.d,
        livetimes=np.full(5, 0.5) * u.h,
        energy_axis=MapAxis.from_energy_bounds("1 TeV", "10 TeV", nbin=1),
        pointing_position=SkyCoord(83.63, 22.01, unit="deg", frame="icrs"),
        spectral_model=PowerLawSpectralModel(amplitude="1e-11 cm-2 s-1 TeV-1"),
        irfs=irfs,
        location=observatory_locations["cta_south"],
    )


# --- Tests for Simulators ---

def test_timmerkonig_simulator_even(common_params, even_obs_times):
    """Test Timmer & Koenig simulator with evenly spaced data."""
    flux, times = TimmerKonig_lightcurve_simulator(
        common_params["psd_model"],
        obs_times=even_obs_times,
        psd_params=common_params["psd_params"],
    )
    assert len(flux) == len(even_obs_times)
    assert np.isfinite(flux).all()

def test_modified_timmerkonig_simulator_uneven(common_params, uneven_obs_times):
    """Test Modified Timmer & Koenig simulator with unevenly spaced data."""
    flux, times = ModifiedTimmerKonig_lightcurve_simulator(
        common_params["psd_model"],
        obs_times=uneven_obs_times,
        psd_params=common_params["psd_params"],
    )
    assert len(flux) == len(uneven_obs_times)
    assert np.isfinite(flux).all()

def test_emmanoulopoulos_simulator(common_params, even_obs_times):
    """Test Emmanoulopoulos light curve simulator."""
    flux, times = Emmanoulopoulos_lightcurve_simulator(
        common_params["pdf_model"],
        common_params["psd_model"],
        obs_times=even_obs_times,
        pdf_params=common_params["pdf_params"],
        psd_params=common_params["psd_params"],
        mean=common_params["mean"],
        std=common_params["std"],
    )
    assert len(flux) == len(even_obs_times)
    assert np.isfinite(flux).all()
    assert (flux > 0).all()


def test_emmanoulopoulos_requires_positive_mean(common_params, even_obs_times):
    """A lognormal PDF cannot be mapped to a zero mean: a clear error is raised."""
    with pytest.raises(ValueError, match="mean"):
        Emmanoulopoulos_lightcurve_simulator(
            common_params["pdf_model"],
            common_params["psd_model"],
            obs_times=even_obs_times,
            pdf_params=common_params["pdf_params"],
            psd_params=common_params["psd_params"],
        )


def test_integer_seed_reproducible(common_params, uneven_obs_times):
    """Plain Python integers are accepted as seeds and give identical results."""
    kwargs = dict(obs_times=uneven_obs_times, psd_params=common_params["psd_params"], random_state=42)
    f1, _ = ModifiedTimmerKonig_lightcurve_simulator(common_params["psd_model"], **kwargs)
    f2, _ = ModifiedTimmerKonig_lightcurve_simulator(common_params["psd_model"], **kwargs)
    np.testing.assert_allclose(f1, f2)


# --- Tests for Fitting and Helper Functions ---

def test_psd_fit(common_params, uneven_obs_times):
    """Test PSD fitting on unevenly simulated data."""
    flux, _ = ModifiedTimmerKonig_lightcurve_simulator(
        common_params["psd_model"],
        uneven_obs_times,
        psd_params=common_params["psd_params"],
        mean=common_params["mean"],
        std=common_params["std"],
    )

    from astropy.timeseries import LombScargle
    ls = LombScargle(uneven_obs_times, flux, flux*0.3)
    freq, power = ls.autopower(nyquist_factor=1, samples_per_peak=1, normalization="psd")
    
    index_fit = psd_fit(
        frequencies=freq,
        power=power,
        obs_times=uneven_obs_times,
        psd=common_params["psd_model"],
        psd_initial=common_params["psd_params"],
        mean=common_params["mean"],
        std=common_params["std"],
        simulator="MTK",
        flux_error=flux*0.3,
        nsims=10,  # Reduced for speed in testing
        nexp=-1,    # Reduced for speed in testing
    )
    assert isinstance(index_fit, np.ndarray)

def test_pdf_fit(common_params, even_obs_times):
    """Test PDF fitting on simulated data."""
    flux, _ = Emmanoulopoulos_lightcurve_simulator(
        common_params["pdf_model"],
        common_params["psd_model"],
        obs_times=even_obs_times,
        pdf_params=common_params["pdf_params"],
        psd_params=common_params["psd_params"],
        mean=common_params["mean"],
        std=common_params["std"]
    )
    
    fit_result = pdf_fit(
        flux=flux,
        obs_times=even_obs_times,
        psd=common_params["psd_model"],
        psd_params=common_params["psd_params"],
        pdf=common_params["pdf_model"],
        pdf_initial=common_params["pdf_params"],
        nsims=100,
        output_type="full",
        bounds=[(0.1, None)]
    )
    assert isinstance(fit_result, OptimizeResult)
    assert fit_result.success

def test_lightcurve_psd_envelope(common_params, uneven_obs_times):
    """Test the PSD envelope generation."""
    flux_err = np.full(len(uneven_obs_times), 0.1)
    
    envelope, freqs = lightcurve_psd_envelope(
        psd=common_params["psd_model"],
        obs_times=uneven_obs_times,
        psd_params=common_params["psd_params"],
        mean=common_params["mean"],
        std=common_params["std"],
        flux_error=flux_err,
        simulator="MTK",
        nsims=10,
    )
    assert envelope.shape[0] == 10
    assert len(freqs) == envelope.shape[1]

# --- Tests for Gammapy Compatibility ---

@pytest.mark.skipif(not GAMMAPY_AVAILABLE, reason="gammapy not available")
class TestGammapyCompat:
    def test_from_flux_points(self, flux_points_object):
        """Test extracting data from a FluxPoints object."""
        times, flux, flux_err = from_flux_points(flux_points_object)
        assert isinstance(times, u.Quantity)
        assert times.unit == u.d
        np.testing.assert_allclose(times.value[:2], [3.5, 10.5])
        assert isinstance(flux, np.ndarray)
        assert len(flux) == 100
        assert len(flux_err) == 100

    @pytest.mark.parametrize("simulator", ["MTK", "EMM"])
    def test_simulate_flux_points(self, common_params, gammapy_setup, simulator):
        """End-to-end run of the gammapy simulation for both simulators."""
        simulated_lc = simulate_flux_points(
            psd_model=common_params["psd_model"],
            psd_params=common_params["psd_params"],
            pdf_model=common_params["pdf_model"],
            pdf_params=common_params["pdf_params"],
            simulator=simulator,
            oversample=2,  # Reduced for speed
            random_state=1,
            **gammapy_setup,
        )
        assert isinstance(simulated_lc, FluxPoints)
        assert simulated_lc.geom.axes["time"].nbin == len(gammapy_setup["obs_starts"])
        times, flux, flux_err = from_flux_points(simulated_lc)
        assert np.isfinite(flux).all()

    def test_simulate_flux_points_reproducible(self, common_params, gammapy_setup):
        """The same seed gives identical flux points (light curve + Poisson counts)."""
        kwargs = dict(
            psd_model=common_params["psd_model"],
            psd_params=common_params["psd_params"],
            pdf_model=common_params["pdf_model"],
            pdf_params=common_params["pdf_params"],
            simulator="EMM",
            oversample=2,
            **gammapy_setup,
        )
        _, f1, _ = from_flux_points(simulate_flux_points(random_state=7, **kwargs))
        _, f2, _ = from_flux_points(simulate_flux_points(random_state=7, **kwargs))
        np.testing.assert_allclose(f1, f2)

    def test_unknown_simulator(self, common_params, gammapy_setup):
        with pytest.raises(ValueError, match="Unknown simulator"):
            simulate_flux_points(
                psd_model=common_params["psd_model"],
                psd_params=common_params["psd_params"],
                simulator="XYZ",
                **gammapy_setup,
            )

if __name__ == "__main__":
    pytest.main()
