import numpy as np
import matplotlib.pyplot as plt
from taurex.opacity.opacity import Opacity
from taurex.cache import OpacityCache, CIACache
from taurex.model import TransmissionModel
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.cia import HitranCIA
from taurex.binning import SimpleBinner


def build_atmosphere(planet, star, xsec_path, cia_path, mol_dict):

    OpacityCache().set_opacity_path(xsec_path)
    CIACache().set_cia_path(cia_path)

    chemistry = TaurexChemistry(fill_gases=['H2', 'He'])
    for mol, ab in mol_dict.items():
        chemistry.addGas(ConstantGas(mol, mix_ratio=ab))

    tm = TransmissionModel(
        planet=planet,
        star=star,
        chemistry=chemistry,
        temperature_profile=Isothermal(1370)
    )
    tm.add_contribution(AbsorptionContribution())
    tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
    tm.add_contribution(RayleighContribution())
    tm.build()

    wngrid, depth, _, _ = tm.model()
    wlgrid = 10000.0/wngrid[::-1]
    uncertainty = np.full_like(depth, 1e-5)  # 10 ppm

    wl_bin = np.logspace(np.log10(0.3), np.log10(50), 2000)
    wn_bin = (10000.0 / wl_bin)[::-1]
    binner = SimpleBinner(wngrid=wn_bin)

    binned_wngrid, binned_depth, _, binned_uncertainty = binner.bin_model(tm.model())
    binned_wlgrid = 10000. / binned_wngrid[::-1]
    binned_depth = binned_depth[::-1]

    return binned_wlgrid, binned_depth, binned_uncertainty

class Model:
    def __init__(self, params_dict):
        self.output_name = params_dict.get("output_name")
        self.planet_name = params_dict.get("planet_name")
        self.xsec_path = params_dict.get("xsec_path")
        self.cia_path = params_dict.get("cia_path")

        self.planet = Planet(
            planet_mass=params_dict.get("planet_mass"),
            planet_radius=params_dict.get("planet_radius"),
            planet_sma=params_dict.get("planet_sma"),
            impact_param=params_dict.get("impact_param"),
            orbital_period=params_dict.get("orbital_period"),
            transit_time=params_dict.get("transit_time"),
        )

        self.star = BlackbodyStar(
            temperature=params_dict.get("temperature"),
            radius=params_dict.get("radius"),
            distance=params_dict.get("distance"),
            magnitudeK=params_dict.get("magnitudeK"),
            mass=params_dict.get("mass"),
            metallicity=params_dict.get("metallicity"),
        )
        self.H2O=params_dict.get('H2O_abundance') 
        self.CH4=params_dict.get('CH4_abundance') 
        self.CO2=params_dict.get('CO2_abundance')
        self.CO=params_dict.get('CO_abundance')

    def main(self):
        molecules = ['H2O', 'CH4', 'CO2', 'CO']
        abundances =[self.H2O, self.CH4, self.CO2, self.CO]
        mol_dict = {molecules[i]: abundances[i] for i in range(4)}
        print (mol_dict)

        binned_wlgrid, binned_depth, binned_uncertainty = build_atmosphere(self.planet, self.star, self.xsec_path, self.cia_path, mol_dict)
        data_out = np.column_stack([binned_wlgrid, binned_depth, binned_uncertainty])
        
        np.savetxt(
            f"{self.output_name}.dat",
            data_out,
         header="wavelength_um transit_depth uncertainty"
        )
        plt.figure(figsize=(7, 4))
        plt.plot(binned_wlgrid, binned_depth)
        plt.xscale('log')
        plt.xlabel('Wavelength $(\mu m)$')
        plt.ylabel('Depth')
        plt.title(f'{self.planet_name} Synthetic spectrum')
        plt.legend()
        plt.grid(alpha=0.2)
        plt.savefig(f'{self.output_name}.png')
        
    def run(self):
        self.main()