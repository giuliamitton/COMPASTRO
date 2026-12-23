import numpy as np
import matplotlib.pyplot as plt
from taurex.opacity.opacity import Opacity
from taurex.cache import OpacityCache, CIACache
from taurex.model import TransmissionModel
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.cia import HitranCIA
from taurex.data.spectrum.observed import ObservedSpectrum
from taurex.optimizer.nestle import NestleOptimizer
from taurex.core.priors import Gaussian

class RetrievalClass:
    def __init__(self, params_dict):
        self.obs = ObservedSpectrum(params_dict['Observational data directorty'])
        xsec_folder = params_dict['Opacity Cross-section directory']
        cia_folder = params_dict['CIA files directory']

        self.planet_name = params_dict['Planet'].get('name')
        self.planet = Planet(planet_mass=params_dict['Planet'].get('mass', 1),
                        planet_radius=params_dict['Planet'].get('radius', 1),
                        planet_sma=params_dict['Planet'].get('semi-major axis', None),
                        orbital_period=params_dict['Planet'].get('period', 2),
                        transit_time=params_dict['Planet'].get('transit duration', 1)*3600
                        )

        self.star = BlackbodyStar(temperature=params_dict['Star'].get('temperature'),
                             radius=params_dict['Star'].get('radius'),
                             distance=params_dict['Star'].get('distance'),
                             magnitudeK=params_dict['Star'].get('magnitude K'),
                             mass=params_dict['Star'].get('mass'),
                             metallicity=params_dict['Star'].get('metallicity')
                             )

        self.molecules = params_dict['Molecules']

        OpacityCache().set_opacity_path(xsec_folder)
        CIACache().set_cia_path(cia_folder)

        self.fitting_parameters = params_dict['Fitting Parameters']
        self.fitting_boundaries = params_dict['Boundaries']

    def model_spectrum(self):
        chemistry = TaurexChemistry(fill_gases=['H2', 'He'])
        for mol in self.molecules:
            chemistry.addGas(ConstantGas(mol, mix_ratio=1e-5))

        self.tm = TransmissionModel(
            planet=self.planet,
            star=self.star,
            chemistry=chemistry,
        )
        self.tm.add_contribution(AbsorptionContribution())
        self.tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        self.tm.add_contribution(RayleighContribution())
        self.tm.build()

        wngrid = self.obs.wavenumberGrid

        self.tm.model(wngrid)

    def fitting(self):
        opt = NestleOptimizer(num_live_points=20)  # Increase to 100-300 for smoother posteriors
        opt.set_model(self.tm)
        opt.set_observed(self.obs)

        for parameter in self.fitting_parameters:
            opt.enable_fit(parameter)
            if parameter in self.molecules:
                opt.set_mode(parameter, 'log')
            opt.set_boundary(parameter, self.fitting_boundaries[parameter])

        # Run the retrieval
        self.solution = opt.fit()
        self.sol = self.solution['solution0']

    def plot_the_spectra(self, output_file='retrived_spectrum.png'):
        plt.plot(self.obs.wavelengthGrid, self.obs.spectrum*100, label='Observed Spectrum')
        plt.plot(self.sol['Spectra']['binned_wlgrid'], self.sol['Spectra']['binned_spectrum']*100, label='TauREx best fit')
        plt.title(f'{self.planet_name} Transmission Spectrum and TauREx best fit')
        plt.xscale('log')
        plt.xlabel('Wavelength $(\mu m)$')
        plt.ylabel('Depth (%)')
        plt.legend()
        plt.grid(alpha=0.2)
        plt.show()
        plt.savefig(output_file)

    def run(self, output_file='retrieved_spectrum.png'):
        self.model_spectrum()
        self.fitting()
        self.plot_the_spectra(output_file)

