const GAMMA: f32 = 1.4;
const WG_SIZE: u32 = 64;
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
//LimO3 radius of the asymptotic region for (rho, rho u, E), in units of each variable per meter
//(Cada 2009, eq. 4.34, with one radius per variable so the indicator works in SI units).
//Tuned on Sod (SI, 1 m pipe); revisit for engine flow
const LIMO3_R: vec3f = vec3f(0.03, 2.6, 1583.0);
//Cells per workgroup in both RK passes, which run WG_SIZE threads. 56 cells make every phase of
//rk_stage_12 fit in one round of 64 threads: u^n for [s - 4, s + 59] (64), u1 for [s - 2, s + 57]
//(60, with 61 faces) and u2 for [s, s + 55]. With 64 cells most phases needed a second round, which
//takes as long as the first. MUST match TILE in main.rs, which sets the workgroup count
const TILE: u32 = 56;
const TILE_Q: u32 = TILE + 8;
const TILE_U1: u32 = TILE + 4;
const TILE_FACES: u32 = TILE + 5;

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
    ///wall temperature in Kelvin, held as wall_T + wall_T_low: a wall changes by much less than
    ///an f32 rounding step each cycle, so wall_T sits on a 1/WALL_GRID K grid and wall_T_low
    ///holds the remainder (see add_to_wall)
    wall_T: f32,
    wall_T_low: f32,
    pipe_id: u32
}

//states1 holds the solution between steps. Within a step states2 holds the second Runge-Kutta stage
//u2 and a copy of the walls; the first stage u1 only exists in workgroup memory (see rk_stage_12).
//First 3 are state values, then the pipe wall. Each pipe has 2 ghost cells at each end
@group(0) @binding(0) var<storage, read_write> states1: array<CellData>;
@group(0) @binding(1) var<storage, read_write> states2: array<CellData>;
//The time step. Each step's rk_stage_3 makes the next step's dt from the cells it has just updated,
//as an atomicMax over dt keys (see dt_key) into one of two slots; the step after that reads it in
//rk_stage_12. Steps alternate slots by the parity of the cycle count, so the slot being read is
//never the one being written, and workgroup 0 of rk_stage_12 empties the other slot (0 = no value).
@group(0) @binding(2) var<storage, read_write> dt_slots: array<atomic<u32>>;
//[0] this step's final dt and [1] its parity, written by rk_stage_12 for rk_stage_3
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;
@group(1) @binding(0) var<storage> params: Params;
@group(1) @binding(1) var<storage, read_write> time_buffer: array<f32>;

//face fluxes; the compiler won't allow TILE_FACES here, so keep these sizes matching TILE_FACES,
//TILE_Q and TILE_U1
var<workgroup> fluxes: array<vec3f, 61>;
//rk_stage_12's tile of u^n and u1
var<workgroup> tile_q: array<vec3f, 64>;
var<workgroup> tile_u1: array<vec3f, 60>;
//dt, loaded once per workgroup so every thread provably sees the same value
var<workgroup> shared_dt: f32;
//rk_stage_3's workgroup minimum of the next dt, as a dt key
var<workgroup> wg_dt: atomic<u32>;

@compute @workgroup_size(WG_SIZE)
fn init(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    if index >= params.total_cells {return;}

    for (var i: u32 = 0; i < arrayLength(&params.pipes); i++) {
        let pipe = params.pipes[i];
        if index >= pipe.start_index && index <= (pipe.start_index + pipe.cell_count + 3) {
            //this cell belongs to this pipe (2 ghosts each side, so the first interior cell is start + 2)
            let half = pipe.cell_count >> 1;
            let state: vec3f = select(pipe.right_init_state, pipe.left_init_state, index <= (pipe.start_index + half + 1));
            let wall_coarse = round(pipe.wall_init_T * WALL_GRID) / WALL_GRID; //see add_to_wall
            states1[index] = CellData(state.x, state.y * state.x, state.z / (GAMMA - 1.0) + 0.5 * state.x * state.y * state.y, wall_coarse, pipe.wall_init_T - wall_coarse, i);
            states2[index] = states1[index];
            //the first step's dt (slot 0, as the cycle count starts at 0). time_buffer, partials and
            //dt_slots start zero-filled, so nothing here resets them (a reset could also erase an
            //error raised by another cell)
            atomicMax(&dt_slots[0], cell_dt_key(vec3f(states1[index].q1, states1[index].q2, states1[index].q3), pipe.dx));
            break;
        }
    }

}

///Conserved variables of a cell in states1 (true) or states2 (false)
fn load_q(index: u32, from_states1: bool) -> vec3f {
    if from_states1 {
        return vec3f(states1[index].q1, states1[index].q2, states1[index].q3);
    }
    return vec3f(states2[index].q1, states2[index].q2, states2[index].q3);
}

fn store_q(index: u32, q: vec3f, to_states1: bool) {
    if to_states1 {
        states1[index].q1 = q.x;
        states1[index].q2 = q.y;
        states1[index].q3 = q.z;
    } else {
        states2[index].q1 = q.x;
        states2[index].q2 = q.y;
        states2[index].q3 = q.z;
    }
}

///The four cells the face i - 1/2 is reconstructed from, as positions within the pipe
struct Stencil {
    rel: vec4<i32>,      //cells i - 2, i - 1, i, i + 1
    first_order: bool,   //use the two cell averages next to the face, unreconstructed
}

///Stencil of the face on the left of the cell at pipe position i_rel. At a flat end the face on the
///boundary is first order and the stencil next to it stops at the end cell, because the ghost holds
///the boundary state rather than a cell average and must not set a slope (Dubois 2001, section 4.4,
///eq. 4.4.18). Other ends use their mirrored ghosts as ordinary cells
fn face_stencil(i_rel: i32, pipe: Pipe) -> Stencil {
    let n = i32(pipe.cell_count);
    let flat_l = pipe.boundaries[0] == 3;
    let flat_r = pipe.boundaries[1] == 3;
    if (flat_l && i_rel == 2) || (flat_r && i_rel == n + 2) {
        return Stencil(vec4<i32>(i_rel - 1, i_rel - 1, i_rel, i_rel), true);
    }
    var rel = vec4<i32>(i_rel - 2, i_rel - 1, i_rel, i_rel + 1);
    if flat_l { rel = max(rel, vec4<i32>(2)); }
    if flat_r { rel = min(rel, vec4<i32>(n + 1)); }
    return Stencil(rel, false);
}

///LimO3 smoothness indicator of a cell for each variable (Cada 2009, eq. 4.34), from the differences
///to its two neighbours, with one radius per variable (LIMO3_R)
fn limo3_eta(d_minus: vec3f, d_plus: vec3f, dx: f32) -> vec3f {
    let scale = LIMO3_R * dx;
    return (d_minus * d_minus + d_plus * d_plus) / (scale * scale);
}

///Value of a cell at one of its faces: the cell value plus half the LimO3 slope (Cada 2009, eq. 4.41,
///with a hard switch for its machine-precision blend). d_face is the difference across that face and
///d_away the one across the other face, both taken in the direction from the other face towards this
///one, so theta = d_away / d_face is positive for monotone data.
///Written with differences so the unlimited branch never forms an infinite ratio
fn limo3_face(q: vec3f, d_face: vec3f, d_away: vec3f, eta: vec3f) -> vec3f {
    //smooth data: the unlimited third-order reconstruction, phi = (2 + theta) / 3 (kappa = 1/3,
    //van Leer and Nishikawa 2021)
    let unlimited = (2.0 * d_face + d_away) / 3.0;
    //otherwise the shock-capturing limiter phi-hat (Cada 2009, eq. 4.23), which is bounded, so theta
    //can be anything finite when d_face is 0
    let safe = abs(d_face) >= vec3f(1e-30);
    let theta = select(vec3f(0.0), d_away / select(vec3f(1.0), d_face, safe), safe);
    let third = (2.0 + theta) / 3.0;
    let phi_hat = max(vec3f(0.0), min(third, max(-0.5 * theta, min(min(2.0 * theta, third), vec3f(1.6)))));
    return q + 0.5 * select(phi_hat * d_face, unlimited, eta <= vec3f(1.0));
}

///HLLC flux at the face between cells qm1 and q0, from values reconstructed with cells qm2 to qp1
///(conserved variables, limited directly), or from the two cell averages if first_order
fn face_flux(qm2: vec3f, qm1: vec3f, q0: vec3f, qp1: vec3f, dx: f32, first_order: bool) -> vec3f {
    var left = decode_all(qm1, GAMMA);
    var right = decode_all(q0, GAMMA);
    if !first_order {
        let d_mid = q0 - qm1;
        let d_left = qm1 - qm2;
        let d_right = qp1 - q0;
        let l = decode_all(limo3_face(qm1, d_mid, d_left, limo3_eta(d_left, d_mid, dx)), GAMMA);
        let r = decode_all(limo3_face(q0, -d_mid, -d_right, limo3_eta(d_mid, d_right, dx)), GAMMA);
        //safety net, not from the papers: if either reconstructed value is nonphysical, the face
        //falls back to the cell averages
        if l.rho > 0.0 && l.p > 0.0 && r.rho > 0.0 && r.p > 0.0 {
            left = l;
            right = r;
        }
    }
    return hllc(left, right, GAMMA);
}

///Runge-Kutta stages 1 and 2 of the third-order SSP scheme: u1 = u^n + dt L(u^n), then
///u2 = 3/4 u^n + 1/4 (u1 + dt L(u1)), written to states2. Each workgroup makes u2 for its TILE cells
///[s, s + TILE - 1]. u1 stays in workgroup memory, which no other workgroup can see, so the tile also
///makes u1 for 2 cells past each edge, from u^n read 4 cells past each edge
@compute @workgroup_size(WG_SIZE)
fn rk_stage_12(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if lid.x == 0 { shared_dt = begin_step(wid.x == 0u); }
    let dt = workgroupUniformLoad(&shared_dt);
    if dt == 0.0 { return; }

    let s = i32(wid.x * TILE);
    let total = i32(params.total_cells);

    //(1) u^n for [s - 4, s + TILE + 3]
    for (var k = lid.x; k < TILE_Q; k += WG_SIZE) {
        let g = s - 4 + i32(k);
        let inside = g >= 0 && g < total;
        tile_q[k] = select(vec3f(0.0), load_q(u32(clamp(g, 0, total - 1)), true), inside);
    }
    workgroupBarrier();

    //(2) stage 1 fluxes at the left faces of cells [s - 2, s + TILE + 2]. Only faces of a pipe's interior
    //cells are made, so a stencil never reaches into the next pipe
    for (var k = lid.x; k < TILE_FACES; k += WG_SIZE) {
        let g = s - 2 + i32(k);
        var f = vec3f(0.0);
        if g >= 0 && g < total {
            let pipe = params.pipes[states1[g].pipe_id];
            let rel = g - i32(pipe.start_index);
            if rel >= 2 && rel <= i32(pipe.cell_count) + 2 {
                let st = face_stencil(rel, pipe);
                let t = st.rel + vec4<i32>(i32(pipe.start_index) - (s - 4)); //positions in tile_q
                f = face_flux(tile_q[t.x], tile_q[t.y], tile_q[t.z], tile_q[t.w], pipe.dx, st.first_order);
            }
        }
        fluxes[k] = f;
    }
    workgroupBarrier();

    //(3) u1 for the interior cells of [s - 2, s + TILE + 1]; ghosts keep u^n until (4)
    for (var k = lid.x; k < TILE_U1; k += WG_SIZE) {
        let g = s - 2 + i32(k);
        var u1 = tile_q[k + 2];
        if g >= 0 && g < total {
            let pipe = params.pipes[states1[g].pipe_id];
            let rel = g - i32(pipe.start_index);
            if rel >= 2 && rel <= i32(pipe.cell_count) + 1 {
                u1 -= (dt / pipe.dx) * (fluxes[k + 1] - fluxes[k]);
            }
        }
        tile_u1[k] = u1;
    }
    workgroupBarrier();

    //(4) ghosts of u1, by the same rule as write_ghosts. A ghost whose source cells are
    //outside the tile isn't used by any of the tile's cells
    for (var k = lid.x; k < TILE_U1; k += WG_SIZE) {
        let g = s - 2 + i32(k);
        if g >= 0 && g < total {
            let pipe = params.pipes[states1[g].pipe_id];
            let rel = g - i32(pipe.start_index);
            let n = i32(pipe.cell_count);
            if rel < 2 || rel > n + 1 {
                let left = rel < 2;
                let layer = select(rel - (n + 2), 1 - rel, left);
                let offset = i32(pipe.start_index) - (s - 2); //tile_u1 position of the pipe's first ghost
                let src = select(n + 1 - layer, 2 + layer, left) + offset;
                let edge = select(n + 1, 2, left) + offset;
                if src >= 0 && src < i32(TILE_U1) && edge >= 0 && edge < i32(TILE_U1) {
                    let kind = pipe.boundaries[select(1, 0, left)];
                    tile_u1[k] = ghost_state(kind, tile_u1[src], tile_u1[edge], select(1.0, -1.0, left));
                }
            }
        }
    }
    workgroupBarrier();

    //(5) stage 2 fluxes at the left faces of cells [s, s + TILE]
    for (var k = lid.x; k < TILE + 1; k += WG_SIZE) {
        let g = s + i32(k);
        var f = vec3f(0.0);
        if g < total {
            let pipe = params.pipes[states1[g].pipe_id];
            let rel = g - i32(pipe.start_index);
            if rel >= 2 && rel <= i32(pipe.cell_count) + 2 {
                let st = face_stencil(rel, pipe);
                let t = st.rel + vec4<i32>(i32(pipe.start_index) - (s - 2)); //positions in tile_u1
                f = face_flux(tile_u1[t.x], tile_u1[t.y], tile_u1[t.z], tile_u1[t.w], pipe.dx, st.first_order);
            }
        }
        fluxes[k] = f;
    }
    workgroupBarrier();

    //(6) this thread's cell: copy its wall for rk_stage_3, then u2
    if lid.x >= TILE { return; }
    let g = s + i32(lid.x);
    if g >= total { return; }
    let index = u32(g);
    states2[index].wall_T = states1[index].wall_T;
    states2[index].wall_T_low = states1[index].wall_T_low;
    let pipe = params.pipes[states1[index].pipe_id];
    let rel = g - i32(pipe.start_index);
    if rel < 2 || rel > i32(pipe.cell_count) + 1 { return; }
    let u1 = tile_u1[lid.x + 2] - (dt / pipe.dx) * (fluxes[lid.x + 1] - fluxes[lid.x]);
    let u2 = 0.75 * tile_q[lid.x + 4] + 0.25 * u1;
    store_q(index, u2, false);
    write_ghosts(index, pipe, rel, i32(pipe.cell_count), u2, false, false);
}

///Flux at the face on the left of the cell at pipe position rel, from u2 in states2
fn stage_3_flux(rel: i32, pipe: Pipe) -> vec3f {
    let st = face_stencil(rel, pipe);
    let t = vec4<u32>(st.rel + vec4<i32>(i32(pipe.start_index)));
    return face_flux(load_q(t.x, false), load_q(t.y, false), load_q(t.z, false), load_q(t.w, false), pipe.dx, st.first_order);
}

///Runge-Kutta stage 3: u^(n+1) = 1/3 u^n + 2/3 (u2 + dt L(u2)), written over u^n in states1. A cell
///reads only its own u^n from states1, so updating in place is safe. Wall friction and heat transfer
///are then applied once per step with the full dt, split from the flux update as before. Each cell
///also gives the next step's dt limit, while its new state is still in registers
@compute @workgroup_size(WG_SIZE)
fn rk_stage_3(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    if lid.x == 0 {
        shared_dt = partials[0];
        atomicStore(&wg_dt, 0u);
    }
    let dt = workgroupUniformLoad(&shared_dt);
    if dt == 0.0 { return; }

    //threads 0 to TILE - 1 own the tile's cells; thread TILE takes the first cell of the next tile,
    //whose left face is the last cell's right face, so every thread makes at most one face
    let global_index = wid.x * TILE + lid.x;
    let in_bounds = global_index < params.total_cells && lid.x <= TILE;
    let pipe = params.pipes[states1[min(global_index, params.total_cells - 1)].pipe_id];
    let pipe_index = i32(global_index) - i32(pipe.start_index);
    let n = i32(pipe.cell_count);
    let is_interior = in_bounds && pipe_index >= 2 && pipe_index <= n + 1;
    let is_right_ghost = in_bounds && pipe_index == n + 2;

    //the first right ghost computes the last interior cell's right face
    if is_interior || is_right_ghost {
        fluxes[lid.x] = stage_3_flux(pipe_index, pipe);         // F_{i-1/2}
    }
    workgroupBarrier();

    //the next step's dt: the workgroup's minimum, then one atomic per workgroup. Every thread has to
    //reach the barrier, so the cell update is a function rather than an early return
    var key = 0u;
    if is_interior && lid.x < TILE { key = stage_3_cell(global_index, lid.x, pipe, pipe_index, n, dt); }
    atomicMax(&wg_dt, key);
    workgroupBarrier();
    if lid.x == 0u {
        atomicMax(&dt_slots[1u - u32(partials[1])], atomicLoad(&wg_dt));
        //the step's time and cycle count move on here, not in rk_stage_12, where every workgroup reads them
        if wid.x == 0u {
            time_buffer[0] += dt;
            time_buffer[1] += 1.0;
        }
    }
}

///One interior cell of rk_stage_3, then its ghosts. Returns the dt key of the cell and those ghosts
fn stage_3_cell(global_index: u32, l: u32, pipe: Pipe, pipe_index: i32, n: i32, dt: f32) -> u32 {
    let u_n = load_q(global_index, true);
    let u2 = load_q(global_index, false);
    //written as u^n + 2/3 (u2 + dt L(u2) - u^n): 2/3 isn't exact in f32, and in the form
    //1/3 u^n + 2/3 (...) its rounding would scale every cell by 1 + 2e-8 each step and create mass
    var new_state = u_n + (2.0 / 3.0) * (u2 - (dt / pipe.dx) * (fluxes[l + 1] - fluxes[l]) - u_n);

    //wall friction, split from the flux update and applied semi-implicitly so it can't reverse the flow.
    //Density and energy are unchanged: the wall does no work, so the lost kinetic energy becomes heat
    let d_i = pipe.inner_diameter;
    let prim = decode_conserved(new_state, GAMMA);
    let flow = wall_flow(prim.x, prim.y, prim.z, d_i);
    new_state.y = new_state.y / (1.0 + friction_rate(flow, prim.x, prim.y, d_i, pipe.roughness_term) * dt);

    //old wall temperatures (the copy in states2); at either pipe end the missing neighbour is the
    //cell itself, so the ends are insulated
    let tw = read_wall_T(global_index);
    let tw_left = select(read_wall_T(global_index - 1), tw, pipe_index == 2);
    let tw_right = select(read_wall_T(global_index + 1), tw, pipe_index == n + 1);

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

    store_q(global_index, new_state, true);
    states1[global_index].wall_T = new_wall.x;
    states1[global_index].wall_T_low = new_wall.y;
    let ghost_key = write_ghosts(global_index, pipe, pipe_index, n, new_state, true, true);
    return max(cell_dt_key(new_state, pipe.dx), ghost_key);
}

///Wall temperature (high, low) at the start of the step, from the copy rk_stage_12 makes in states2
fn read_wall_T(index: u32) -> vec2f {
    return vec2f(states2[index].wall_T, states2[index].wall_T_low);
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


///Conserved ghost state for boundary type kind (1 transmissive, 2 closed, 3 flat end), from the
///interior cell it mirrors (src) and the end cell (edge). outward is +1 at a pipe's right end and -1
///at its left. Transmissive and closed ends mirror the pipe: the inner ghost copies the end cell and
///the outer ghost the next cell in, with the velocity flipped for a closed end (Toro 2009, eqs. 14.6
///and 14.7). A flat end gives both ghosts its boundary state
fn ghost_state(kind: u32, src: vec3f, edge: vec3f, outward: f32) -> vec3f {
    if kind == 3 {
        return flat_end_ghost(edge, outward, params.atmos_p, params.atmos_T + 273.15);
    }
    return vec3f(src.x, select(src.y, -src.y, kind == 2), src.z);
}

///Ghosts written by the thread that makes the interior cell they copy, in the same pass, so no pass
///is needed between the Runge-Kutta passes. q is the new state of the cell at pipe position rel, in
///states1 (true) or states2 (false). Left end: cell 2 makes ghost 1 and cell 3 ghost 0; a flat end
///gives both ghosts cell 2's boundary state. The right end is the mirror image. Neither Runge-Kutta
///pass reads the ghosts it writes. If with_dt, returns the ghosts' dt key (0 if none were written)
fn write_ghosts(index: u32, pipe: Pipe, rel: i32, n: i32, q: vec3f, to_states1: bool, with_dt: bool) -> u32 {
    let kind_l = pipe.boundaries[0];
    let kind_r = pipe.boundaries[1];
    var key = 0u;
    if rel == 2 {
        let g = ghost_state(kind_l, q, q, -1.0);
        store_q(index - 1u, g, to_states1);
        if kind_l == 3u { store_q(index - 2u, g, to_states1); }
        if with_dt { key = max(key, cell_dt_key(g, pipe.dx)); }
    }
    if rel == 3 && kind_l != 3u {
        let g = ghost_state(kind_l, q, q, -1.0);
        store_q(index - 3u, g, to_states1);
        if with_dt { key = max(key, cell_dt_key(g, pipe.dx)); }
    }
    if rel == n + 1 {
        let g = ghost_state(kind_r, q, q, 1.0);
        store_q(index + 1u, g, to_states1);
        if kind_r == 3u { store_q(index + 2u, g, to_states1); }
        if with_dt { key = max(key, cell_dt_key(g, pipe.dx)); }
    }
    if rel == n && kind_r != 3u {
        let g = ghost_state(kind_r, q, q, 1.0);
        store_q(index + 3u, g, to_states1);
        if with_dt { key = max(key, cell_dt_key(g, pipe.dx)); }
    }
    return key;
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
fn hllc(d_l: Decoded, d_r: Decoded, gamma: f32) -> vec3f {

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

///dt as a key for atomicMax: the bits of a positive f32 sort like a u32's, so the inverted bits put the
///smallest dt on the largest key. A zero-filled slot then means "no value yet", and 0xFFFFFFFF means
///dt = 0, which stops the run
fn dt_key(dt: f32) -> u32 {
    return ~bitcast<u32>(dt);
}

///dt key of a cell's CFL limit, from its conserved state. Raises errors 3 and 4 for a nonphysical
///state and 2 for a NaN limit; NaN would otherwise never win the atomicMax. Every cell and ghost goes
///through here once per step, so these are the solver's state checks
fn cell_dt_key(q: vec3f, dx: f32) -> u32 {
    let c = decode_conserved(q, GAMMA);
    if !(c.x > 0.0) {
        raise_error(3);
        return 0xFFFFFFFFu;
    } else if !(c.z > 0.0) {
        raise_error(4);
        return 0xFFFFFFFFu;
    }
    let dt = params.courant * dx / (abs(c.y) + sqrt(GAMMA * c.z / c.x));
    if dt != dt {
        raise_error(2);
        return 0xFFFFFFFFu;
    }
    return dt_key(dt);
}

///Thread 0 of every rk_stage_12 workgroup: this step's dt from the slot rk_stage_3 filled, or 0 if
///the run is over. Every workgroup gets the same answer from the same inputs (the slot, t and the
///cycle count, which nothing writes during rk_stage_12); only workgroup 0 records the outcome
fn begin_step(books: bool) -> f32 {
    if time_buffer[3] != 0.0 { return 0.0; } //finished, or an error was raised

    let parity = u32(time_buffer[1]) & 1u;
    let key = atomicLoad(&dt_slots[parity]);
    var dt = bitcast<f32>(~key);
    let t = time_buffer[0];
    var outcome = 0.0; //0 run on, -1 finished, otherwise an error code

    if key == 0u || dt >= F32_MAX {
        outcome = 1.0;
    } else if dt == 0.0 {
        outcome = -1.0; //a cell raised an error, already recorded
    } else if t >= params.t_max {
        outcome = -1.0;
    } else if time_buffer[1] >= MAX_CYCLES {
        outcome = 5.0;
    } else if (t + dt) > params.t_max {
        dt = params.t_max - t; //land exactly on the time limit
    }
    if outcome != 0.0 { dt = 0.0; }

    if books {
        if outcome > 0.0 { raise_error(outcome); }
        if outcome == -1.0 { time_buffer[3] = 1.0; }
        partials[0] = dt;
        partials[1] = f32(parity);
        atomicStore(&dt_slots[1u - parity], 0u); //emptied for rk_stage_3 to fill
    }
    return dt;
}

//1 -> dt == F32_MAX
//2 -> dt = NaN
//3 -> nonphysical density
//4 -> nonphysical pressure
//5 -> cycle limit reached
fn raise_error(error_id: f32) {
    time_buffer[2] = error_id;           //error flag for the CPU
    time_buffer[3] = 1.0;                //tell the CPU, and the next rk_stage_12, that the run is over
}
