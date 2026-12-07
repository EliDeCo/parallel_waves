# References

Sources behind the solver and what each one was used for. Line numbers are as of 6 December 2026 and will drift as the code changes, so look up the function name if a link is off. Python files are in `../python-playground/`.

**Source key**
- **Folder:** the PDF is in `rusty research/GPU`, and the citation was checked against it.
- **Secondhand:** cited through a paper in the folder.
- **Not in folder:** cited from memory. Check the details before using it formally.

## Used in the code

### Toro, E. F. (2009). *Riemann solvers and numerical methods for fluid dynamics: A practical introduction* (3rd ed.). Springer. https://doi.org/10.1007/b79761
*Folder.* The finite-volume method, ghost-cell boundaries, CFL timestep and HLLC flux.
- **Godunov-type finite-volume update** (§6.3): the flux differences in [`rk_stage_12`](assets/shaders/shader.wgsl#L273) and [`rk_stage_3`](assets/shaders/shader.wgsl#L393)
- **Timestep from the Courant condition** (§6.3.2): [`cell_dt_key`](assets/shaders/shader.wgsl#L834), reduced in [`rk_stage_3`](assets/shaders/shader.wgsl#L393) and finalized in [`begin_step`](assets/shaders/shader.wgsl#L854); `COURANT` in [main.rs](src/main.rs#L11)
- **Two ghost cells per end for higher-order schemes, mirrored for transmissive and reflective (closed) ends** (§14.2, eqs. 14.6–14.7; the one-ghost version is §6.3.3): [`ghost_state`](assets/shaders/shader.wgsl#L511) and [`write_ghosts`](assets/shaders/shader.wgsl#L523); `GHOSTS` in [main.rs](src/main.rs#L16)
- **HLLC flux and star states** (§10.4–10.6): [`hllc`](assets/shaders/shader.wgsl#L660); Python mirror `hllc` in `solver.py`
- **Exact shock and rarefaction wave functions** (§4.2, eqs. 4.6–4.7): the same formulas used in [`flat_end_wave`](assets/shaders/shader.wgsl#L560)
- **Exact Riemann solver and its sampling** (ch. 4): the Sod reference in `test_muscl.py`

### Toro, E. F., Spruce, M., & Speares, W. (1994). Restoration of the contact surface in the HLL-Riemann solver. *Shock Waves, 4*(1), 25–34. https://doi.org/10.1007/BF01414629
*Folder (`HLLC.pdf`).* The original HLLC solver, which restores the contact wave missing from HLL. Used in [`hllc`](assets/shaders/shader.wgsl#L660).

### Batten, P., Clarke, N., Lambert, C., & Causon, D. M. (1997). On the choice of wavespeeds for the HLLC Riemann solver. *SIAM Journal on Scientific Computing, 18*(6), 1553–1570. https://doi.org/10.1137/S1064827593260140
*Not in folder; cited in Toro (2009).* HLLC wave speeds (the wider of the local and Roe-averaged estimates) and the contact speed. Used in [`hllc`](assets/shaders/shader.wgsl#L660), steps (1)–(3).

### van Leer, B., & Nishikawa, H. (2021). Towards the ultimate understanding of MUSCL: Pitfalls in achieving third-order accuracy. *Journal of Computational Physics, 446*, 110640. https://doi.org/10.1016/j.jcp.2021.110640
*Folder (`MUSCL.pdf`).* The κ = 1/3 finite-volume reconstruction, which is third order on cell averages, used as the unlimited branch of [`limo3_face`](assets/shaders/shader.wgsl#L234). Also the reasons Sod is compared against exact cell averages in `test_muscl.py`, and why the split wall sources limit the order (Pitfall 6).

### Čada, M. (2009). *Compact third-order limiter functions for finite volume methods* (Doctoral thesis No. 18346). ETH Zurich. https://doi.org/10.3929/ethz-a-005907275
*Folder (`limiter.pdf`).* The LimO3 limiter, applied directly to the conserved variables.
- **Shock-capturing limiter φ̂** (eq. 4.23, the generic Φ of eq. 4.19 with α = 0.5, β = 2, γ = 1.6): [`limo3_face`](assets/shaders/shader.wgsl#L234)
- **Smoothness indicator η** (eq. 4.34): [`limo3_eta`](assets/shaders/shader.wgsl#L224), with the radius r as `LIMO3_R` (see "Not taken from a paper")
- **LimO3 switch** (eq. 4.41): [`limo3_face`](assets/shaders/shader.wgsl#L234)
- **SSP33 time integration** (eq. 6.2): [`rk_stage_12`](assets/shaders/shader.wgsl#L273) and [`rk_stage_3`](assets/shaders/shader.wgsl#L393)

### Shu, C.-W., & Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing schemes. *Journal of Computational Physics, 77*(2), 439–471. https://doi.org/10.1016/0021-9991(88)90177-5
*Secondhand, through Čada (2009), eq. 6.2, which lists it as 1989.* The three-stage third-order SSP Runge–Kutta scheme in [`rk_stage_12`](assets/shaders/shader.wgsl#L273) and [`rk_stage_3`](assets/shaders/shader.wgsl#L393). van Leer & Nishikawa cite the same scheme through Gottlieb, S., Shu, C.-W., & Tadmor, E. (2001), Strong stability-preserving high-order time discretization methods, *SIAM Review, 43*(1), 89–112.

### Dubois, F. (2001). Partial Riemann problem, boundary conditions, and gas dynamics. In L. Tourrette & L. Halpern (Eds.), *Absorbing boundaries and layers, domain decomposition methods: Applications to large scale computations* (pp. 16–77). Nova Science Publishers. arXiv:1101.2752
*Folder.* The flat-end (open pipe end) boundary.
- **Wave curves** (eqs. 1.3.19, 1.4.20, 1.6.12–1.6.13): [`flat_end_wave`](assets/shaders/shader.wgsl#L560)
- **Outflow:**
  - Subsonic outflow as a pressure outlet at p∞ (eq. 3.4.11).
  - Choked and supersonic exits.
  - Code: [`flat_end_ghost`](assets/shaders/shader.wgsl#L578)
- **Inflow:** the isentropic nozzle (§3.4), the `K = 0` case of [`flat_end_inlet_law`](assets/shaders/shader.wgsl#L643), used by [`flat_end_inflow`](assets/shaders/shader.wgsl#L617)
- **Higher order at a fluid boundary** (§4.4, eq. 4.4.18): the boundary face uses the end cell's average and the boundary face sets no slope. Code: [`face_stencil`](assets/shaders/shader.wgsl#L209)
- **Python:** `outflow_unfitted`, the inflow models and `OpenEnd` in `bc_models.py`

### Borisenko, V. I., Kutishchev, M. A., & Mukoid, V. P. (1999). Numerical simulation of gas-dynamic processes in a pipe open at one end. *Journal of Applied Mechanics and Technical Physics, 40*(1), 63–68.
*Folder.* Its fitted open-end drag (ξ) was implemented, tested and then **removed**, so no current shader code uses it. Its experimental blowdown figures were used for comparison in the playground. Python: `outflow_drag` in `bc_models.py`.

### Haaland, S. E. (1983). Simple and explicit formulas for the friction factor in turbulent pipe flow. *Journal of Fluids Engineering, 105*(1), 89–90. https://doi.org/10.1115/1.3240948
*Folder.* Turbulent Darcy friction factor, eq. (5).
- [`haaland`](assets/shaders/shader.wgsl#L718)
- The roughness term `(K/3.7D)^1.11`, precomputed in [`Pipe::new`](src/main.rs#L179)
- Used by [`friction_rate`](assets/shaders/shader.wgsl#L737), and, at zero roughness, as the smooth friction factor in [`gas_heat_coefficient`](assets/shaders/shader.wgsl#L766)
- Python: `haaland` in `friction.py`

### Gnielinski, V. (2013). On heat transfer in tubes. *International Journal of Heat and Mass Transfer, 63*, 134–140. https://doi.org/10.1016/j.ijheatmasstransfer.2013.04.015
*Folder.* Gas-to-wall Nusselt number.
- **Laminar:** eq. (7), uniform wall temperature: [`nusselt_laminar`](assets/shaders/shader.wgsl#L748)
- **Turbulent:** eq. (2), with the gas factor `K` from eq. (4): [`nusselt_turbulent`](assets/shaders/shader.wgsl#L756)
- **Blend:** the straight line between Re 2300 and 4000, eqs. (16)–(17): [`gas_heat_coefficient`](assets/shaders/shader.wgsl#L766)
- **Entrance factor:** `1 + (d/L)^(2/3)` in [`Pipe::new`](src/main.rs#L188)
- **Constants:** `GNIELINSKI_*` and `RE_HEAT_*`
- **Python:** `nusselt_laminar`, `nusselt_turbulent` and `nusselt` in `heat.py`

### Gnielinski, V. (2015). Corrigendum to "On heat transfer in tubes." *International Journal of Heat and Mass Transfer, 81*, 638. https://doi.org/10.1016/j.ijheatmasstransfer.2014.10.063
*Folder (end of the Gnielinski PDF).* Corrected Konakov friction factor, eq. (6). Only used to reproduce the paper's figures, in `konakov` in `heat.py` and in `test_heat.py`.

### Thole, K. A., Lynch, S. P., & Wildgoose, A. J. (2021). Review of advances in convective heat transfer developed through additive manufacturing. In *Advances in Heat Transfer* (Vol. 53, pp. 249–325). Elsevier. https://doi.org/10.1016/bs.aiht.2021.06.004
*Folder.* Source of Norris's rough-pipe heat transfer correction, eq. (5), and its cap at f/f₀ = 4. Used in `NORRIS_N`, `NORRIS_MAX_RATIO` and [`gas_heat_coefficient`](assets/shaders/shader.wgsl#L766). Python: `norris` in `heat.py`.

### Norris, R. H. (1971). Some simple approximate heat transfer correlations for turbulent flow in ducts with surface roughness. In *Augmentation of convective heat and mass transfer*. American Society of Mechanical Engineers.
*Secondhand, through Thole et al. (2021), who cite it as reported in Kays & Crawford (1987).* The correlation `Nu/Nu₀ = (f/f₀)^(0.68·Pr^0.215)`, in the same code as above.

### Kays, W. M., & Crawford, M. E. (1987). *Convective heat and mass transfer* (2nd ed.). McGraw-Hill.
*Secondhand.* The book through which Thole et al. cite Norris.

### Sutherland, W. (1893). The viscosity of gases and molecular force. *The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science, 36*(223), 507–531. https://doi.org/10.1080/14786449308620508
*Not in folder.* Viscosity of air against temperature. The constants used (1.716e-5 Pa·s, 273.15 K, 110.4 K) are the commonly tabulated values for air.
- [`viscosity`](assets/shaders/shader.wgsl#L711), `SUTHERLAND_*`
- Feeds Reynolds number, friction, gas conductivity (μ·cp/Pr) and the outside air properties
- Python: `viscosity` in `friction.py`

### Churchill, S. W., & Chu, H. H. S. (1975). Correlating equations for laminar and turbulent free convection from a horizontal cylinder. *International Journal of Heat and Mass Transfer, 18*(9), 1049–1053. https://doi.org/10.1016/0017-9310(75)90222-7
*Not in folder.* Natural convection from the outside of the pipe. Used in [`outside_heat_coefficient`](assets/shaders/shader.wgsl#L781) and `CHURCHILL_CHU_PR`. Python: `outside_h` in `heat.py`.

### Bergman, T. L., Lavine, A. S., Incropera, F. P., & DeWitt, D. P. (2011). *Fundamentals of heat and mass transfer* (7th ed.). Wiley.
*Not in folder; edition not checked.* Wall material properties at 300 K from Table A.1: density, specific heat and conductivity for plain carbon steel and AISI 304. Used in [`Material::properties`](src/main.rs#L90). Python: `MILD_STEEL` and `STAINLESS_304` in `heat.py`.

### Sod, G. A. (1978). A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws. *Journal of Computational Physics, 27*(1), 1–31. https://doi.org/10.1016/0021-9991(78)90023-2
*Not in folder; described in Toro (2009).* The shock-tube test case in the default setup in [`main`](src/main.rs#L245), and the accuracy test in `test_muscl.py`.

### Colebrook, C. F. (1939). Turbulent flow in pipes, with particular reference to the transition region between the smooth and rough pipe laws. *Journal of the Institution of Civil Engineers, 11*(4), 133–156. https://doi.org/10.1680/ijoti.1939.13150
*Secondhand, through Haaland (1983).* Used only as the reference that Haaland is checked against in the Python tests, in `colebrook` in `friction.py`.

## In the folder but not used in the code

- **Churchill, S. W. (1977). Friction-factor equation spans all fluid-flow regimes. *Chemical Engineering, 84*(24), 91–92.** A single friction equation covering laminar, transitional and turbulent flow.
- **Winning, H. K., & Coole, T. (2013). Explicit friction factor accuracy and computational efficiency for turbulent flow in pipes. *Flow, Turbulence and Combustion, 90*(1), 1–27. https://doi.org/10.1007/s10494-012-9419-7** A comparison of 28 explicit approximations to Colebrook–White.
- **Galindo, J., Luján, J. M., Serrano, J. R., Dolz, V., & Guilain, S. (2006). Description of a heat transfer model suitable to calculate transient processes of turbocharged diesel engines with one-dimensional gas-dynamic codes. *Applied Thermal Engineering, 26*(1), 66–76. https://doi.org/10.1016/j.applthermaleng.2005.04.010** A heat transfer model for exhaust manifolds in 1D engine codes.
- **Piscaglia, F., Montorfano, A., Onorati, A., & Ferrari, G. (2010). *Modeling of pressure wave reflection from open-ends in I.C.E. duct systems* (SAE Technical Paper 2010-01-1051). SAE International. https://doi.org/10.4271/2010-01-1051** An open-end boundary condition that accounts for acoustic radiation.

## Not taken from a paper

These were derived for this project, so they have no citation:
- **Laminar–turbulent friction blend.** 64/Re (Hagen–Poiseuille) up to Re 2229, Haaland from Re 3408, and a straight line between them. The thresholds came out of your own design discussion. Code: [`friction_rate`](assets/shaders/shader.wgsl#L737).
- **Friction applied as a separate implicit step.** `(ρu)/(1 + k·dt)`, with energy left unchanged. Applied once per step after the last Runge–Kutta stage. Code: [`stage_3_cell`](assets/shaders/shader.wgsl#L444).
- **Gas–wall exchange.** Implicit in both temperatures, so energy is conserved between gas and wall. Conduction along the wall is explicit, with insulated ends. Code: [`stage_3_cell`](assets/shaders/shader.wgsl#L462).
- **Wall temperature stored as coarse grid plus remainder.** Keeps f32 precision. Code: [`add_to_wall`](assets/shaders/shader.wgsl#L499).
- **Flat-end inflow details:**
  - The total-pressure-loss law, which keeps entropy from decreasing (K = 0 gives Dubois exactly).
  - The HLLC-line chord-slope start plus Newton steps.
  - Code: [`flat_end_inflow`](assets/shaders/shader.wgsl#L617) and [`flat_end_inlet_law`](assets/shaders/shader.wgsl#L643).
- **Runge–Kutta storage on two buffers.** Stages 1 and 2 run in one pass with u1 kept in workgroup memory, using a halo of 2 cells (u^n read 4 cells past each edge of the tile). u2 goes to the second buffer, and stage 3 overwrites u^n in place. Each workgroup makes 56 cells (`TILE`) with 64 threads, so every phase of `rk_stage_12` is one round. Code: [`rk_stage_12`](assets/shaders/shader.wgsl#L273) and [`rk_stage_3`](assets/shaders/shader.wgsl#L393).
- **Two dispatches per step.** See `docs/solver_optimization.md` (S1):
  - **Ghosts:** the thread that updates a cell also writes the ghost cells that copy it. Code: [`write_ghosts`](assets/shaders/shader.wgsl#L523).
  - **The next step's dt:** `rk_stage_3` makes it from each new state while it is still in registers. Code: [`stage_3_cell`](assets/shaders/shader.wgsl#L437).
  - **Encoding:** dt is held as an atomicMax key (the inverted bits of the f32), so the largest key is the smallest dt. Code: [`dt_key`](assets/shaders/shader.wgsl#L827).
  - **Slots:** two of them, alternating by cycle parity. One is read while the other is written.
  - **Finalizing:** the next step's `rk_stage_12` finalizes dt, applying the same checks the old reduction pass did. Code: [`begin_step`](assets/shaders/shader.wgsl#L854).
- **LimO3 details:**
  - One radius per conserved variable, in SI units per meter, because η is not dimensionless. The thesis uses one r on unitless data. Tuned on Sod. Code: `LIMO3_R`.
  - A hard switch at η = 1 in place of the machine-precision ε blend of eq. 4.41.
  - The reconstruction written with differences, not ratios.
  - Code: [`limo3_eta`](assets/shaders/shader.wgsl#L224) and [`limo3_face`](assets/shaders/shader.wgsl#L234).
- **Positivity fallback.** A face whose reconstructed density or pressure is not positive uses the cell averages instead. Code: [`face_flux`](assets/shaders/shader.wgsl#L249).
