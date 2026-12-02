const GAMMA: f32 = 1.4;
const WG_SIZE: u32 = 64;
//specifically for timestep reduction
const REDOX_WG_SIZE: u32 = 256; 
const NUM_REDOX_WG: u32 = 256;
const TOTAL_THREADS: u32 = REDOX_WG_SIZE * NUM_REDOX_WG;
const F32_MAX: f32 = 3.4028235e+38;
//The f32 cycle counter stops incrementing at 2^24, so stop before reaching it
const MAX_CYCLES: f32 = 16000000.0;
//Gas constant in J/(kg K), used to get ambient total enthalpy and density from atmos_T
const GAS_R: f32 = 287.05;
//Total pressure lost entering a flat end, in dynamic heads. 0 is an ideal rounded entrance
const FLAT_END_INLET_LOSS: f32 = 0.0;
//Newton steps for the flat end inflow speed
const FLAT_END_INLET_STEPS: i32 = 2;
//Wall friction is laminar (f = 64/Re) up to this Reynolds number
const RE_LAMINAR: f32 = 2229.0;
//Wall friction is Haaland's turbulent formula from this Reynolds number, with a straight line in Re between
const RE_TURBULENT: f32 = 3408.0;
//Sutherland's law for air: reference viscosity in Pa s, at the reference temperature in K
const SUTHERLAND_MU_REF: f32 = 1.716e-5;
const SUTHERLAND_T_REF: f32 = 273.15;
//Sutherland constant for air, K
const SUTHERLAND_S: f32 = 110.4;
const PI: f32 = 3.14159265;
//Specific heat at constant pressure, J/(kg K): GAMMA * GAS_R / (GAMMA - 1)
const GAS_CP: f32 = 1004.675;
//Prandtl number of air, taken as constant (Gnielinski 2013 uses 0.7 for air)
const GAS_PR: f32 = 0.7;
//Pr^(2/3) - 1 and (2 / (1 + 22 Pr))^(1/6) for GAS_PR, used in Gnielinski's eqs. (2) and (7)
const GNIELINSKI_PR23: f32 = -0.21162648;
const GNIELINSKI_PR_LAM: f32 = 0.70420271;
//Gnielinski's Nusselt number is laminar up to this Reynolds number and turbulent from the next,
//with a straight line in Re between (eqs. 16, 17)
const RE_HEAT_LAMINAR: f32 = 2300.0;
const RE_HEAT_TURBULENT: f32 = 4000.0;
//Gnielinski's gas temperature correction exponent for air, K = (T_gas/T_wall)^n
const GNIELINSKI_AIR_N: f32 = 0.45;
//Norris's rough-pipe correction Nu/Nu_smooth = (f/f_smooth)^n with n = 0.68 Pr^0.215, for GAS_PR
//(Norris 1971 via Kays and Crawford; Thole, Lynch and Wildgoose 2021, eq. 5)
const NORRIS_N: f32 = 0.62980339;
//Norris found no further gain in heat transfer beyond this friction factor ratio
const NORRIS_MAX_RATIO: f32 = 4.0;
//Gravity, m/s^2, for natural convection outside the pipe
const GRAVITY: f32 = 9.81;
//Stefan-Boltzmann constant, W/(m^2 K^4)
const STEFAN_BOLTZMANN: f32 = 5.670374e-8;
//0.387 / [1 + (0.559/Pr)^(9/16)]^(8/27) for GAS_PR, from Churchill and Chu's horizontal cylinder
const CHURCHILL_CHU_PR: f32 = 0.32092244;
//Steps per Kelvin of the grid the coarse part of a wall temperature sits on (see add_to_wall)
const WALL_GRID: f32 = 1024.0;

struct Params {
    courant: f32,
    t_max: f32,
    total_cells: u32,
    ///Pa
    atmos_p: f32,
    ///Celsius
    atmos_T: f32,
    pipes: array<Pipe>
}

struct Pipe {
    cell_count: u32,
    length: f32,
    dx: f32,
    ///density, velocity, pressure
    left_init_state: vec3f,
    ///meters
    outer_diameter: f32,
    ///density, velocity, pressure
    right_init_state: vec3f,
    start_index: u32,
    boundaries: array<u32, 2>,
    ///equivalent sand-grain roughness, meters
    roughness: f32,
    ///Haaland's (K/(3.7D))^1.11, precomputed on the CPU
    roughness_term: f32,
    ///meters
    wall_thickness: f32,
    ///meters
    inner_diameter: f32,
    ///outer surface emissivity, 0 to 1
    emissivity: f32,
    ///initial wall temperature, Kelvin
    wall_init_T: f32,
    ///wall heat capacity per meter of pipe, J/(m K)
    wall_capacity: f32,
    ///wall axial conductance k A_wall, W m/K
    wall_conductance: f32,
    ///inner diameter over pipe length
    d_over_L: f32,
    ///Gnielinski's entrance factor 1 + (d/L)^(2/3)
    entrance_factor: f32,
}


struct Decoded {
    q: vec3f,     //conserved variables (rho, rho*u, E)
    rho: f32,    //density
    u: f32,      //velocity
    p: f32,      //pressure
    h: f32,      //specific total enthalpy
    euler: vec3f, //physical euler flux
    a: f32,      //speed of sound
}

struct CellData {
    q1: f32,
    q2: f32,
    q3: f32,
    ///meters
    outer_diameter: f32,
    ///meters
    wall_thickness: f32,
    ///wall temperature in Kelvin, held as wall_T + wall_T_low: a wall changes by much less than
    ///an f32 rounding step each cycle, so wall_T sits on a 1/WALL_GRID K grid and wall_T_low
    ///holds the remainder (see add_to_wall)
    wall_T: f32,
    wall_T_low: f32,
    pipe_id: u32
}

//if step count % 2 == 0, read from states1 and write to states2; otherwise do the opposite
//first 3 are state values, then the pipe wall
@group(0) @binding(0) var<storage, read_write> states1: array<CellData>;
@group(0) @binding(1) var<storage, read_write> states2: array<CellData>;
@group(0) @binding(2) var<storage, read_write> decoded: array<Decoded>;
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;
@group(1) @binding(0) var<storage> params: Params;
@group(1) @binding(1) var<storage, read_write> time_buffer: array<f32>;

//Compiler wont allow using 2*REDOX_WG_SIZE here, make sure this matches ALWAYS
var<workgroup> scratch: array<f32, 256>;
//compiler won't allow using WG_SIZE + 1 here
var<workgroup> fluxes: array<vec3f, 65>;

@compute @workgroup_size(WG_SIZE)
fn init(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if index >= params.total_cells {return;}

    for (var i: u32 = 0; i < arrayLength(&params.pipes); i++) {
        let pipe = params.pipes[i];
        if index >= pipe.start_index && index <= (pipe.start_index + pipe.cell_count + 1) {
            //this cell belongs to this pipe
            let half = pipe.cell_count >> 1;
            let state: vec3f = select(pipe.right_init_state, pipe.left_init_state, index <= (pipe.start_index + half));
            let wall_coarse = round(pipe.wall_init_T * WALL_GRID) / WALL_GRID; //see add_to_wall
            states1[index] = CellData(state.x, state.y * state.x, state.z / (GAMMA - 1.0) + 0.5 * state.x * state.y * state.y, pipe.outer_diameter, pipe.wall_thickness, wall_coarse, pipe.wall_init_T - wall_coarse, i);
            states2[index] = states1[index];
            break;
        }
    }

    //ensure total time elapsed and total cycles are properly initialized
    if index == 0 {
        time_buffer[0] = 0;
        time_buffer[1] = 0;
        time_buffer[2] = 0;
        time_buffer[3] = 0;
        partials[0] = 1; //initialize dt to a nonzero number
    }

}

@compute @workgroup_size(WG_SIZE)
fn update(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,  
) {
    let global_index = gid.x;
    let in_bounds = global_index < params.total_cells;
    let pipe = params.pipes[states1[global_index].pipe_id];
    let pipe_index = global_index - pipe.start_index;
    let is_interior = in_bounds && pipe_index >= 1 && pipe_index <= pipe.cell_count;
    let is_right_ghost = in_bounds && pipe_index == pipe.cell_count + 1;

    // The right ghost computes the last interior cell's right face
    if is_interior || is_right_ghost {
        fluxes[lid.x] = hllc(global_index - 1, GAMMA); // F_{i-1/2}
    }
    if is_interior && lid.x == WG_SIZE - 1 {
        fluxes[WG_SIZE] = hllc(global_index, GAMMA);   // F_{i+1/2}
    }
    workgroupBarrier();

    let dt = partials[0];
    if !is_interior || dt == 0.0 { return; }

    let odd = time_buffer[1] % 2 == 1;
    let old_state = select(
        vec3f(states2[global_index].q1, states2[global_index].q2, states2[global_index].q3),
        vec3f(states1[global_index].q1, states1[global_index].q2, states1[global_index].q3),
        odd,
    );

    var new_state = old_state - (dt / pipe.dx) * (fluxes[lid.x + 1] - fluxes[lid.x]);

    //wall friction, split from the flux update and applied semi-implicitly so it can't reverse the flow.
    //Density and energy are unchanged: the wall does no work, so the lost kinetic energy becomes heat
    let d_i = pipe.inner_diameter;
    let prim = decode_conserved(new_state, GAMMA);
    let flow = wall_flow(prim.x, prim.y, prim.z, d_i);
    new_state.y = new_state.y / (1.0 + friction_rate(flow, prim.x, prim.y, d_i, pipe.roughness_term) * dt);

    //old wall temperatures; at either pipe end the missing neighbour is the cell itself, so the ends are insulated
    let tw = read_wall_T(global_index, odd);
    let tw_left = select(read_wall_T(global_index - 1, odd), tw, pipe_index == 1);
    let tw_right = select(read_wall_T(global_index + 1, odd), tw, pipe_index == pipe.cell_count);

    //(1) conduction along the wall, explicit
    let laplacian = (tw_left.x - 2.0 * tw.x + tw_right.x) + (tw_left.y - 2.0 * tw.y + tw_right.y);
    let d_cond = dt * pipe.wall_conductance * laplacian / (pipe.dx * pipe.dx * pipe.wall_capacity);
    var wall_T = tw.x + tw.y + d_cond;

    //(2) gas-wall heat exchange (Gnielinski 2013 with Haaland's friction factor), implicit in both
    //temperatures, so it conserves energy between them and can't overshoot. Per meter of pipe
    let gas = decode_conserved(new_state, GAMMA);
    let gas_T = gas.z / (gas.x * GAS_R);
    let h = gas_heat_coefficient(flow, d_i, pipe.d_over_L, pipe.entrance_factor, pipe.roughness_term, gas_T, wall_T);
    let area = 0.25 * PI * d_i * d_i;
    let g = h * PI * d_i * dt;
    let gas_capacity = gas.x * GAS_R / (GAMMA - 1.0) * area;
    let heat = g * (wall_T - gas_T) / (1.0 + g * (1.0 / gas_capacity + 1.0 / pipe.wall_capacity));
    new_state.z += heat / area;
    let d_exchange = -heat / pipe.wall_capacity;
    wall_T += d_exchange;

    //(3) loss from the outside of the wall to still ambient air, implicit in the wall temperature
    let atmos_T = params.atmos_T + 273.15;
    let g_out = outside_heat_coefficient(wall_T, atmos_T, params.atmos_p, pipe.outer_diameter, pipe.emissivity)
        * PI * pipe.outer_diameter * dt / pipe.wall_capacity;
    let d_out = g_out * (atmos_T - wall_T) / (1.0 + g_out);

    let new_wall = add_to_wall(tw, d_cond + d_exchange + d_out);

    //write to the correct buffer (this will never branch)
    if odd {
        states2[global_index].q1 = new_state.x;
        states2[global_index].q2 = new_state.y;
        states2[global_index].q3 = new_state.z;
        states2[global_index].wall_T = new_wall.x;
        states2[global_index].wall_T_low = new_wall.y;
    } else {
        states1[global_index].q1 = new_state.x;
        states1[global_index].q2 = new_state.y;
        states1[global_index].q3 = new_state.z;
        states1[global_index].wall_T = new_wall.x;
        states1[global_index].wall_T_low = new_wall.y;
    }
}

///Wall temperature (high, low) from the buffer being read this cycle
fn read_wall_T(index: u32, odd: bool) -> vec2f {
    return select(
        vec2f(states2[index].wall_T, states2[index].wall_T_low),
        vec2f(states1[index].wall_T, states1[index].wall_T_low),
        odd,
    );
}

///Adds a small change to a wall temperature held as (coarse, fine). The change goes into the fine
///part, then whole 1/WALL_GRID K steps move to the coarse part. Every operation here is exact in f32
///while the coarse part is below 16384 K, so changes far smaller than an f32 rounding step at the wall
///temperature still add up. (Kahan summation's (a + b) - a was simplified away by the shader compiler)
fn add_to_wall(t: vec2f, delta: f32) -> vec2f {
    let fine = t.y + delta;
    let step = trunc(fine * WALL_GRID) / WALL_GRID;
    return vec2f(t.x + step, fine - step);
}


@compute @workgroup_size(2)
fn apply_boundaries(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let pipe = params.pipes[wg_id.x]; //1 workgroup per pipe

    // lid == 0 means left boundary, lid == 1 means right boundary
    let left_ghost = pipe.start_index;
    let right_ghost = left_ghost + pipe.cell_count + 1;
    
    let ghost_id = select(right_ghost, left_ghost, lid.x == 0);
    let edge_id = select(right_ghost - 1, left_ghost + 1, lid.x == 0);

    let edge = select(
        vec3f(states1[edge_id].q1, states1[edge_id].q2, states1[edge_id].q3),
        vec3f(states2[edge_id].q1, states2[edge_id].q2, states2[edge_id].q3),
        time_buffer[1] % 2 == 1,
    );

    //transmissive by default
    var new_ghost = edge; 

    //change to mirrored closed end if selected (flips velocity against itself equally)
    new_ghost.y = select(new_ghost.y, -new_ghost.y, pipe.boundaries[lid.x] == 2);

    //if flat end (abrupt pipe end open to atmosphere) is chosen
    if pipe.boundaries[lid.x] == 3 {
        new_ghost = flat_end_ghost(edge, select(1.0, -1.0, lid.x == 0), params.atmos_p, params.atmos_T + 273.15);
    }

    if time_buffer[1] % 2 == 1 {
        states2[ghost_id].q1 = new_ghost.x;
        states2[ghost_id].q2 = new_ghost.y;
        states2[ghost_id].q3 = new_ghost.z;
    } else {
        states1[ghost_id].q1 = new_ghost.x;
        states1[ghost_id].q2 = new_ghost.y;
        states1[ghost_id].q3 = new_ghost.z;
    }
}

///The wave that joins the end cell (rho, p, a) to a boundary pressure
struct FlatEndWave {
    f: f32,     //velocity change across the wave, so boundary velocity = u - f
    rho: f32,   //density on the boundary side of the wave
}

///Rarefaction or shock curve from the end cell to the given pressure
///(Dubois 2001, eqs. 1.3.19, 1.4.20, 1.6.12, 1.6.13)
fn flat_end_wave(pressure: f32, rho: f32, p: f32, a: f32) -> FlatEndWave {
    if pressure > p { //shock
        let mu2 = (GAMMA - 1.0) / (GAMMA + 1.0);
        return FlatEndWave(
            (pressure - p) * sqrt((1.0 - mu2) / (rho * (pressure + mu2 * p))),
            rho * (pressure + mu2 * p) / (p + mu2 * pressure),
        );
    }

    //rarefaction
    return FlatEndWave(
        2.0 * a / (GAMMA - 1.0) * (pow(pressure / p, (GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0),
        rho * pow(pressure / p, 1.0 / GAMMA),
    );
}

///Returns the conserved ghost state for a flat pipe end open to atmosphere.
///`outward` is +1 at the right end of a pipe and -1 at the left end.
fn flat_end_ghost(edge: vec3f, outward: f32, atmos_p: f32, atmos_T: f32) -> vec3f {
    let cell = decode_conserved(edge, GAMMA);
    let rho = cell.x;
    let u = cell.y * outward; //positive when leaving the pipe
    let p = cell.z;
    let a = sqrt(GAMMA * p / rho);
    let wave = flat_end_wave(atmos_p, rho, p, a);

    //the pipe can't push gas out against atmosphere, so air comes in
    if u - wave.f <= 0.0 {
        return flat_end_inflow(rho, u, p, a, wave.f, outward, atmos_p, atmos_T);
    }

    //the pressure at which the wave stands still at the exit: a sonic point inside
    //a rarefaction for subsonic flow, or a stationary normal shock for supersonic flow
    let a_sonic = (2.0 * a + (GAMMA - 1.0) * u) / (GAMMA + 1.0);
    let mach2 = u * u / (a * a);
    let p_crit = select(
        p * (1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (mach2 - 1.0)),
        p * pow(a_sonic / a, 2.0 * GAMMA / (GAMMA - 1.0)),
        u < a,
    );

    //the wave can't lower the exit to atmospheric pressure, so the exit is choked or supersonic
    if p_crit >= atmos_p {
        if u >= a {
            return edge; //nothing travels back into the pipe
        }
        let rho_sonic = rho * pow(a_sonic / a, 2.0 / (GAMMA - 1.0));
        return flat_end_conserved(rho_sonic, a_sonic * outward, p_crit);
    }

    //subsonic exit at atmospheric pressure (Dubois 2001, eq. 3.4.11)
    return flat_end_conserved(wave.rho, (u - wave.f) * outward, atmos_p);
}

///Ambient air entering the pipe. Total enthalpy stays at its ambient value, so density comes from
///the air and not from the pipe. The pipe side is a straight line through the end cell whose slope
///z is the wave curve's chord from p to atmos_p, so q reaches zero exactly at the switch to outflow.
fn flat_end_inflow(rho: f32, u: f32, p: f32, a: f32, wave_f: f32, outward: f32, atmos_p: f32, atmos_T: f32) -> vec3f {
    let h = GAMMA / (GAMMA - 1.0) * GAS_R * atmos_T;
    let q_max = sqrt(2.0 * (GAMMA - 1.0) * h / (GAMMA + 1.0)); //the entering air goes sonic
    let dp = atmos_p - p;
    let z = select(rho * a, dp / wave_f, abs(dp) > 1e-4 * atmos_p);

    //start from the line meeting Bernoulli, which has a closed form
    let d = p + z * u - atmos_p;
    let rho_atmos = atmos_p / (GAS_R * atmos_T);
    let root = sqrt(max(z * z - 2.0 * (1.0 + FLAT_END_INLET_LOSS) * rho_atmos * d, 0.0));
    var q = clamp(-2.0 * d / (z + root), 0.0, q_max);

    //then solve the line against the compressible law
    for (var i = 0; i < FLAT_END_INLET_STEPS; i++) {
        let law = flat_end_inlet_law(q, h, atmos_p);
        q = clamp(q - (p + z * (q + u) - law.x) / (z - law.y), 0.0, q_max);
    }

    let pressure = flat_end_inlet_law(q, h, atmos_p).x;
    let rho_b = GAMMA / (GAMMA - 1.0) * pressure / (h - 0.5 * q * q);
    return flat_end_conserved(rho_b, -q * outward, pressure);
}

///Returns the inlet pressure at inflow speed q, and its slope dP/dq. The air loses
///FLAT_END_INLET_LOSS dynamic heads of total pressure, then expands isentropically, so entropy
///can't fall. With no loss this is the isentropic nozzle of Dubois 2001, section 3.4.
fn flat_end_inlet_law(q: f32, h: f32, atmos_p: f32) -> vec2f {
    let c = GAMMA / (GAMMA - 1.0);
    let x = q * q / (2.0 * h);
    let b = 1.0 - x;
    let bc1 = pow(b, c - 1.0);
    let denom = 1.0 + FLAT_END_INLET_LOSS * c * x * bc1;
    let pressure = atmos_p * b * bc1 / denom;
    let slope = -c / b - FLAT_END_INLET_LOSS * c * (bc1 - x * (c - 1.0) * bc1 / b) / denom;
    return vec2f(pressure, pressure * slope * q / h);
}

fn flat_end_conserved(rho: f32, u: f32, p: f32) -> vec3f {
    return vec3f(rho, rho * u, p / (GAMMA - 1.0) + 0.5 * rho * u * u);
}

///Returns the HLLC flux between two decoded states, using the wave speeds of
///Batten, Clarke, Lambert & Causon (1997).
fn hllc(index: u32, gamma: f32) -> vec3f {
    let d_l = decoded[index];
    let d_r = decoded[index+1];

    //(1) Roe averages of velocity, total enthalpy and sound speed
    let k = sqrt(d_r.rho / d_l.rho);
    let roe_u = (k * d_r.u + d_l.u) / (k + 1.0);
    let roe_h = (k * d_r.h + d_l.h) / (k + 1.0);
    let roe_a = sqrt((gamma - 1.0) * (roe_h - 0.5 * roe_u * roe_u));

    //(2) outer wave speeds: the wider of the local and the Roe-averaged estimate
    let s_l = min(d_l.u - d_l.a, roe_u - roe_a);
    let s_r = max(d_r.u + d_r.a, roe_u + roe_a);

    //(3) contact speed: the one value that gives the same star pressure on both sides
    let m_l = d_l.rho * (s_l - d_l.u);
    let m_r = d_r.rho * (s_r - d_r.u);
    let s_m = (d_r.p - d_l.p + m_l * d_l.u - m_r * d_r.u) / (m_l - m_r);

    //(4) which side of the contact the interface (x/t = 0) lies on
    let left = s_m >= 0.0;

    //(5) pick that side's data, field by field
    let q_k = select(d_r.q, d_l.q, left);
    let vel_k = select(d_r.u, d_l.u, left);
    let p_k = select(d_r.p, d_l.p, left);
    let f_k = select(d_r.euler, d_l.euler, left);
    let m_k = select(m_r, m_l, left);
    let s_k = select(s_r, s_l, left);
    
    //(6) outer wave speed clamped to zero: supersonic cases then return F_L or F_R unchanged
    let s_k0 = select(max(s_r, 0.0), min(s_l, 0.0), left);

    //(7) star state next to the contact on side K
    let rho_s = m_k / (s_k - s_m);
    let p_s = p_k + m_k * (s_m - vel_k);
    let e_s = (q_k.z * (s_k - vel_k) - p_k * vel_k + p_s * s_m) / (s_k - s_m);
    let q_s = vec3f(rho_s, rho_s * s_m, e_s);

    //(8) F*_K = F_K + S_K (U*_K - U_K)
    return f_k + s_k0 * (q_s - q_k);
}

///Computes the physical euler flux
fn euler_flux(rho: f32, u: f32, p: f32, h:f32) -> vec3f {
    return vec3f(
        rho * u,                     //mass flux,
        rho * u * u + p,             //momentum flux
        rho * u * h,                 //energy flux
    );
}

///Dynamic viscosity of air in Pa s at temperature T in K (Sutherland's law)
fn viscosity(T: f32) -> f32 {
    let ratio = T / SUTHERLAND_T_REF;
    return SUTHERLAND_MU_REF * ratio * sqrt(ratio) * (SUTHERLAND_T_REF + SUTHERLAND_S) / (T + SUTHERLAND_S);
}

///Darcy friction factor for turbulent flow (Haaland 1983, eq. 5):
///1/sqrt(f) = -1.8 log10(6.9/Re + (K/(3.7D))^1.11)
fn haaland(re: f32, roughness_term: f32) -> f32 {
    let inv_sqrt_f = -1.8 * 0.30103 * log2(6.9 / re + roughness_term); //log10(x) = log2(x) log10(2)
    return 1.0 / (inv_sqrt_f * inv_sqrt_f);
}

///Gas viscosity and Reynolds number next to the wall, shared by friction and heat transfer
struct WallFlow {
    mu: f32,    //dynamic viscosity, Pa s
    re: f32,    //Reynolds number on the inner diameter
}

fn wall_flow(rho: f32, u: f32, p: f32, diameter: f32) -> WallFlow {
    let mu = viscosity(p / (rho * GAS_R));
    return WallFlow(mu, rho * abs(u) * diameter / mu);
}

///Momentum decay rate k in 1/s from wall friction, so d(rho u)/dt = -k rho u.
///Darcy's wall stress gives k = f|u|/(2D), with f = 64/Re (laminar) up to RE_LAMINAR, Haaland from
///RE_TURBULENT, and a straight line in Re between them
fn friction_rate(flow: WallFlow, rho: f32, u: f32, diameter: f32, roughness_term: f32) -> f32 {
    //max() pins Haaland at its RE_TURBULENT value inside the blend, and avoids Re = 0
    let w = clamp((flow.re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR), 0.0, 1.0);
    let f = mix(64.0 / RE_LAMINAR, haaland(max(flow.re, RE_TURBULENT), roughness_term), w);

    //laminar f|u|/(2D) with f = 64/Re, written without dividing by Re so u = 0 is safe
    let laminar = 32.0 * flow.mu / (rho * diameter * diameter);
    return select(f * abs(u) / (2.0 * diameter), laminar, flow.re <= RE_LAMINAR);
}

///Mean laminar Nusselt number over the pipe for a uniform wall temperature (Gnielinski 2013, eq. 7)
fn nusselt_laminar(re: f32, d_over_L: f32) -> f32 {
    let x = max(re * GAS_PR * d_over_L, 1e-30);
    let nu2 = 1.615 * pow(x, 1.0 / 3.0) - 0.7; //cubed below by multiplying, as it can be negative
    let nu3 = GNIELINSKI_PR_LAM * sqrt(x);
    return pow(3.66 * 3.66 * 3.66 + 0.7 * 0.7 * 0.7 + nu2 * nu2 * nu2 + nu3 * nu3 * nu3, 1.0 / 3.0);
}

///Turbulent Nusselt number (Gnielinski 2013, eq. 2) with Darcy friction factor f, for air
fn nusselt_turbulent(re: f32, f: f32, entrance_factor: f32, gas_T: f32, wall_T: f32) -> f32 {
    let f8 = f / 8.0;
    return f8 * (re - 1000.0) * GAS_PR / (1.0 + 12.7 * sqrt(f8) * GNIELINSKI_PR23)
        * entrance_factor * pow(gas_T / wall_T, GNIELINSKI_AIR_N);
}

///Gas-side heat transfer coefficient in W/(m^2 K): Gnielinski's laminar Nusselt number up to
///RE_HEAT_LAMINAR, his turbulent one from RE_HEAT_TURBULENT, and a straight line in Re between
///(eqs. 16, 17). The turbulent one is for a smooth pipe (Haaland's smooth friction factor in place of
///Konakov's), raised for roughness by Norris's correlation. Gas conductivity is mu cp / Pr
fn gas_heat_coefficient(flow: WallFlow, diameter: f32, d_over_L: f32, entrance_factor: f32, roughness_term: f32, gas_T: f32, wall_T: f32) -> f32 {
    //min() and max() pin each end of the line at its threshold value
    let re_turb = max(flow.re, RE_HEAT_TURBULENT);
    let f_smooth = haaland(re_turb, 0.0);
    let f_rough = haaland(re_turb, roughness_term);
    let norris = pow(min(f_rough / f_smooth, NORRIS_MAX_RATIO), NORRIS_N);
    let nu_turb = nusselt_turbulent(re_turb, f_smooth, entrance_factor, gas_T, wall_T) * norris;
    let nu_lam = nusselt_laminar(min(flow.re, RE_HEAT_LAMINAR), d_over_L);
    let w = clamp((flow.re - RE_HEAT_LAMINAR) / (RE_HEAT_TURBULENT - RE_HEAT_LAMINAR), 0.0, 1.0);
    return mix(nu_lam, nu_turb, w) * flow.mu * GAS_CP / (GAS_PR * diameter);
}

///Heat transfer coefficient in W/(m^2 K) from the outside of a horizontal pipe to still air:
///natural convection (Churchill and Chu 1975) plus radiation to surroundings at the air temperature.
///Air properties are taken at the film temperature
fn outside_heat_coefficient(wall_T: f32, air_T: f32, air_p: f32, diameter: f32, emissivity: f32) -> f32 {
    let film_T = 0.5 * (wall_T + air_T);
    let mu = viscosity(film_T);
    let kinematic = mu * GAS_R * film_T / air_p;
    let diffusivity = kinematic / GAS_PR;
    let rayleigh = GRAVITY * abs(wall_T - air_T) * diameter * diameter * diameter / (film_T * kinematic * diffusivity);
    let nusselt = 0.60 + CHURCHILL_CHU_PR * pow(max(rayleigh, 1e-30), 1.0 / 6.0);
    let convection = nusselt * nusselt * mu * GAS_CP / (GAS_PR * diameter);

    //h (T_wall - T_air) equals emissivity sigma (T_wall^4 - T_air^4)
    let radiation = emissivity * STEFAN_BOLTZMANN * (wall_T * wall_T + air_T * air_T) * (wall_T + air_T);
    return convection + radiation;
}

///Decodes the conserved variables into primitive variables (ρ, u, p)
fn decode_conserved(q: vec3f, gamma: f32) -> vec4f {
    let rho = q.x; //first component is just density
    let u = q.y / rho; // u = (rho*u)/rho
    let p = (gamma - 1.0) * (q.z - 0.5 * rho * u * u); //p = (γ-1)*(rho*E - 0.5*rho*u^2)
    let h = (q.z + p) / rho; //specific total enthalpy
    return vec4f(rho, u, p, h);
}

//Decodes the conserved variables into primitive variables, sound speed and euler flux
fn decode_all(q: vec3f, gamma: f32) -> Decoded {
    let conserved = decode_conserved(q, gamma);

    let rho = conserved.x;
    let u = conserved.y;
    let p = conserved.z;
    let h = conserved.w;

    return Decoded(
        q,
        rho,
        u,
        p,
        h,
        euler_flux(rho, u, p , h),
        sqrt(gamma * p / rho)
    );
}

//gets the local timestep for this cell
fn get_timestep(index: u32) -> f32 {
    let pipe = params.pipes[states1[index].pipe_id];
    return params.courant * pipe.dx / (abs(decoded[index].u) + decoded[index].a);
}

//reduce all cells to just 256 partials
@compute @workgroup_size(REDOX_WG_SIZE)
fn redox_pass_1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id)  lid: vec3<u32>,
    @builtin(workgroup_id)         wid: vec3<u32>,
) {
    if partials[0] == 0 { return; }
    let n = params.total_cells;

    //grid stride loop
    var local_min = F32_MAX;
    for (var i = gid.x; i < n; i += TOTAL_THREADS) {
        let v = get_timestep(i);
        local_min = min(v, local_min);
    }

    scratch[lid.x] = local_min;
    workgroupBarrier();

    var stride = REDOX_WG_SIZE >> 1;
    while stride > 0 {
        if lid.x < stride {
            scratch[lid.x] = min(scratch[lid.x], scratch[lid.x + stride]);
        }

        workgroupBarrier();
        stride >>= 1;
    }

    if lid.x == 0 {
        partials[wid.x] = scratch[0];
    }
}

//reduces all 256 partials with a single workgroup to get the final minimum
@compute @workgroup_size(REDOX_WG_SIZE)
fn redox_pass_2(@builtin(local_invocation_id) lid: vec3<u32>) {
    //if simulation is already over, end early
    if partials[0] == 0 { return; }

    scratch[lid.x] = partials[lid.x];
    workgroupBarrier();

    var stride = REDOX_WG_SIZE >> 1;
    while stride > 0 {
        if lid.x < stride {
            scratch[lid.x] = min(scratch[lid.x], scratch[lid.x + stride]);
        }

        workgroupBarrier();
        stride >>= 1;
    }

    //thread 0 gives final answers
    if lid.x == 0 {
        var dt = scratch[0];
        var t = time_buffer[0];

        if dt != dt {
            raise_error(2);
            return;
        } else if dt >= F32_MAX {
            raise_error(1);
            return;
        } 

        //check if simulation is finished, and set dt to 0 if it is
        if t >= params.t_max {
            partials[0] = 0.0;
            time_buffer[3] = 1.0;
            return;
        }

        if time_buffer[1] >= MAX_CYCLES {
            raise_error(5);
            return;
        }

        //land exactly on the time limit
        if (t + dt) > params.t_max {
            dt = params.t_max - t;
        }

        t += dt;

        time_buffer[0] = t; //update total elapsed time
        time_buffer[1] += 1; //update cycle counter
        partials[0] = dt; //update dt
    }
}
//1 -> dt == F32_MAX
//2 -> dt = NaN
//3 -> nonphysical density
//4 -> nonphysical pressure
//5 -> cycle limit reached
fn raise_error(error_id: f32) {
    time_buffer[2] = error_id;           //error flag for the CPU
    time_buffer[3] = 1.0;                //tell the CPU the simulation is over
    partials[0] = 0.0;                   //stop all passes
}

//Decodes the entire pipe and stores it in memory
@compute @workgroup_size(WG_SIZE)
fn decode_pipe(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let index = gid.x;
    if index >= params.total_cells //out of bounds
    || partials[0] == 0 //simulation over
    { return; }

    var q: vec3f;
    if time_buffer[1] % 2 == 0 {
        q = vec3f(states1[index].q1, states1[index].q2, states1[index].q3);
    } else {
        q = vec3f(states2[index].q1, states2[index].q2, states2[index].q3);
    }

    let d = decode_all(q, GAMMA);

    if !(d.rho > 0.0) {
        raise_error(3);
    } else if !(d.p > 0.0) {
        raise_error(4);
    }

    decoded[index] = d;
}