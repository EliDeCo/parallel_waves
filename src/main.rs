#![allow(non_snake_case)]

use bevy::{
    app::ScheduleRunnerPlugin, prelude::*, /*time::common_conditions::on_timer,*/
    window::ExitCondition, winit::WinitPlugin,
};
use bevy_shader_plugin::prelude::*;
use std::time::{Duration, Instant};

const SHADER_PATH: &str = "shaders/shader.wgsl";
const COURANT: f32 = 0.9;
const T_MAX: f32 = 6.9541e-4; //seconds; matches t = 0.2 in the unitless Sod problem
const SUBSTEPS: u32 = 500;
const GAMMA: f32 = 1.4;
///Ghost cells at each end of a pipe (the third-order reconstruction reads 2 cells past a face)
const GHOSTS: u32 = 2;
///Cells per workgroup in the Runge-Kutta passes. MUST match TILE in the shader
const TILE: u32 = 56;
///Most pipes one junction can join. MUST match the junction array sizes in the shader
const MAX_BRANCHES: usize = 16;
///junction_slot of a pipe end that no junction has joined
const NO_JUNCTION: u32 = u32::MAX;

//name tags
struct States1;
struct States2;
///[0] = this step's dt, [1] = its parity (see dt_slots in the shader)
struct Partials;
///two slots for the next step's dt, as atomicMax keys (see dt_slots in the shader)
struct DtSlots;
///[0] = elapsed time, [1] = frame count, [2] = error code, [3] = finished flag
struct TimeBuffer;
///each junction's state and branch fluxes (JunctionWork), GPU-only
struct Junctions;


#[derive(Resource, ShaderType, Clone, Default)]
struct Params {
    courant: f32,
    t_max: f32,
    total_cells: u32,
    ///Pa
    atmos_p: f32,
    ///Celsius
    atmos_T: f32,
    #[shader(size(runtime))]
    pipes: Box<[Pipe]>,
}

#[derive(Resource)]
struct TimeData {
    done: bool,
    timer: Instant,
}

#[derive(ShaderType, Clone, Copy, Default)]
struct CellData {
    q1: f32,
    q2: f32,
    q3: f32,
    ///Kelvin, held as wall_T + wall_T_low: the wall changes by less than an f32 rounding step
    ///each cycle, so wall_T sits on a 1/1024 K grid and wall_T_low holds the remainder
    ///(see add_to_wall in the shader)
    wall_T: f32,
    wall_T_low: f32,
    pipe_id: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Boundary {
    ///1
    Transmissive,
    ///2
    Closed,
    ///3: flat pipe end open to atmosphere, with both outflow and inflow
    FlatEnd,
    ///4: joined to a junction by Network::add_junction
    Junction,
}

impl Boundary {
    ///The boundary's code in the shader
    fn code(self) -> u32 {
        match self {
            Boundary::Transmissive => 1,
            Boundary::Closed => 2,
            Boundary::FlatEnd => 3,
            Boundary::Junction => 4,
        }
    }
}

///One end of a pipe
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum End {
    Left,
    Right,
}

///Pipe wall material. Properties are at 300 K (Incropera, Fundamentals of Heat and Mass Transfer, table A.1)
enum Material {
    ///Plain carbon steel
    MildSteel,
    ///AISI 304 stainless steel
    StainlessSteel304,
    Custom {
        ///kg/m^3
        density: f32,
        ///J/(kg K)
        specific_heat: f32,
        ///W/(m K)
        conductivity: f32,
    },
}

impl Material {
    ///Returns density in kg/m^3, specific heat in J/(kg K) and thermal conductivity in W/(m K)
    fn properties(&self) -> (f32, f32, f32) {
        match *self {
            Material::MildSteel => (7854.0, 434.0, 60.5),
            Material::StainlessSteel304 => (7900.0, 477.0, 14.9),
            Material::Custom { density, specific_heat, conductivity } => (density, specific_heat, conductivity),
        }
    }
}

#[derive(ShaderType, Clone, Default)]
struct Pipe {
    ///Real cell count
    cell_count: u32,
    ///meters
    length: f32,
    dx: f32,
    ///density, velocity, pressure
    left_init_state: Vec3,
    ///meters
    outer_diameter: f32,
    ///density, velocity, pressure
    right_init_state: Vec3,
    start_index: u32,
    boundaries: [u32; 2],
    ///Equivalent sand-grain roughness, meters
    roughness: f32,
    ///Haaland's (K/(3.7D))^1.11, precomputed
    roughness_term: f32,
    ///meters
    wall_thickness: f32,
    ///meters
    inner_diameter: f32,
    ///Outer surface emissivity, 0 to 1
    emissivity: f32,
    ///Initial wall temperature, Kelvin
    wall_init_T: f32,
    ///Wall heat capacity per meter of pipe, rho c A_wall, J/(m K)
    wall_capacity: f32,
    ///Wall axial conductance, k A_wall, W m/K
    wall_conductance: f32,
    ///Inner diameter over pipe length, for Gnielinski's laminar Nusselt number
    d_over_L: f32,
    ///Gnielinski's entrance factor 1 + (d/L)^(2/3)
    entrance_factor: f32,
    ///At a Junction end: junction index * MAX_BRANCHES + branch index (set by Network::add_junction).
    ///NO_JUNCTION otherwise
    junction_slot: [u32; 2],
}

impl Pipe {
    ///Creates a new Pipe instance. Lengths are in meters (roughness is equivalent sand-grain roughness)
    ///and the initial wall temperature is in Kelvin
    fn new(
        outer_diameter: f32,
        wall_thickness: f32,
        cell_count: u32,
        length: f32,
        roughness: f32,
        material: Material,
        emissivity: f32,
        wall_T: f32,
        start_index: u32,
        left_init_state: Vec3,
        right_init_state: Vec3,
        left_boundary: Boundary,
        right_boundary: Boundary
    ) -> Self {
        let left = left_boundary.code();
        let right = right_boundary.code();
        let inner_diameter = outer_diameter - 2.0 * wall_thickness;
        let wall_area = std::f32::consts::PI / 4.0 * (outer_diameter * outer_diameter - inner_diameter * inner_diameter);
        let (density, specific_heat, conductivity) = material.properties();
        let d_over_L = inner_diameter / length;
        Self {
            cell_count,
            length,
            dx: length / cell_count as f32,
            outer_diameter,
            left_init_state,
            right_init_state,
            start_index,
            boundaries: [left, right],
            roughness,
            //Haaland 1983, eq. (5)
            roughness_term: (roughness / (3.7 * inner_diameter)).powf(1.11),
            wall_thickness,
            inner_diameter,
            emissivity,
            wall_init_T: wall_T,
            wall_capacity: density * specific_heat * wall_area,
            wall_conductance: conductivity * wall_area,
            d_over_L,
            //Gnielinski 2013, eq. (2)
            entrance_factor: 1.0 + d_over_L.powf(2.0 / 3.0),
            junction_slot: [NO_JUNCTION; 2],
        }
    }
}

///A junction's state, or one of its fluxes: mass, momentum (3D) and energy, per unit volume or area
#[derive(ShaderType, Clone, Copy, Default)]
struct Junction5 {
    mass: f32,
    energy: f32,
    momentum: Vec3,
}

///The three Runge-Kutta stage fluxes of one branch, from the junction into the pipe (3D, per unit area)
#[derive(ShaderType, Clone, Copy, Default)]
struct BranchFluxes {
    f1: Junction5,
    f2: Junction5,
    f3: Junction5,
}

///A junction's working data on the GPU (see the Junctions buffer in the shader)
#[derive(ShaderType, Clone, Copy, Default)]
struct JunctionWork {
    ///conserved state (rho, rho v, rho e)
    state: Junction5,
    branches: [BranchFluxes; MAX_BRANCHES],
}

///One pipe end joined to a junction
#[derive(ShaderType, Clone, Copy, Default)]
struct BranchDef {
    ///unit vector from the junction into the pipe
    normal: Vec3,
    ///the pipe's bore area, m^2
    area: f32,
    ///global index of the pipe's end cell at the junction
    end_cell: u32,
    ///+1 if the pipe's left end is at the junction (pipe axis = normal), -1 for its right end
    sign: f32,
}

///A junction as built by Network::add_junction (Hong & Kim 2011, the ghost junction method)
#[derive(ShaderType, Clone, Copy, Default)]
struct JunctionDef {
    branch_count: u32,
    ///m^3: half the sum of the end cells' volumes, i.e. (n/2) times their mean
    volume: f32,
    ///initial density (kg/m^3) and pressure (Pa)
    rho0: f32,
    p0: f32,
    ///initial velocity, m/s
    velocity0: Vec3,
    ///sum of area * normal over the branches, m^2 (S in Hong & Kim eq. 11)
    wall: Vec3,
    branches: [BranchDef; MAX_BRANCHES],
}

///Every junction, for the shader. Holds one unused entry when there are none (a binding can't be empty)
#[derive(Resource, ShaderType, Clone, Default)]
struct JunctionDefs {
    count: u32,
    #[shader(size(runtime))]
    junctions: Box<[JunctionDef]>,
}

///A pipe in a Network, as returned by Network::add_pipe
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PipeId(usize);

///A junction in a Network, as returned by Network::add_junction
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct JunctionId(usize);

///The whole layout: every pipe and junction. Other components will also be kept here
#[derive(Default)]
struct Network {
    pipes: Vec<Pipe>,
    junctions: Vec<JunctionDef>,
    total_cells: u32,
}

impl Network {
    ///Adds a pipe. Diameters, thickness, length and roughness (equivalent sand-grain) are in meters,
    ///emissivity is 0 to 1 and the initial wall temperature is in Kelvin. An end that will be joined
    ///to a junction takes Boundary::Junction
    fn add_pipe(
        &mut self,
        outer_diameter: f32,
        wall_thickness: f32,
        cell_count: u32,
        length: f32,
        roughness: f32,
        material: Material,
        emissivity: f32,
        wall_T: f32,
        left_init_state: Vec3,
        right_init_state: Vec3,
        left_boundary: Boundary,
        right_boundary: Boundary
    ) -> PipeId {
        let start_index = self.total_cells;
        self.pipes.push(Pipe::new(
            outer_diameter,
            wall_thickness,
            cell_count,
            length,
            roughness,
            material,
            emissivity,
            wall_T,
            start_index,
            left_init_state,
            right_init_state,
            left_boundary,
            right_boundary
        ));
        self.total_cells += cell_count + 2 * GHOSTS; //also include the ghost cells at both ends
        PipeId(self.pipes.len() - 1)
    }

    ///Joins pipe ends at a junction (Hong & Kim 2011, the ghost junction method). Each branch is a
    ///pipe, which of its ends meets the junction (that end must be Boundary::Junction), and the
    ///direction from the junction into that pipe in 3D (any length). The junction starts with
    ///density rho (kg/m^3), velocity (m/s) and pressure p (Pa). Losses at the junction come from
    ///the branch directions and areas; no loss coefficients are needed
    fn add_junction(&mut self, branches: &[(PipeId, End, Vec3)], rho: f32, velocity: Vec3, p: f32) -> JunctionId {
        let n = branches.len();
        assert!((2..=MAX_BRANCHES).contains(&n), "a junction joins 2 to {MAX_BRANCHES} pipe ends, not {n}");
        let j = self.junctions.len();
        let mut def = JunctionDef { branch_count: n as u32, rho0: rho, p0: p, velocity0: velocity, ..Default::default() };
        let mut end_volumes = 0.0;
        for (k, &(PipeId(id), end, direction)) in branches.iter().enumerate() {
            assert!(id < self.pipes.len(), "junction {j}: there is no pipe {id}");
            let pipe = &mut self.pipes[id];
            let e = match end { End::Left => 0, End::Right => 1 };
            assert!(pipe.boundaries[e] == Boundary::Junction.code(), "junction {j}: pipe {id}'s {end:?} end must be Boundary::Junction");
            assert!(pipe.junction_slot[e] == NO_JUNCTION, "junction {j}: pipe {id}'s {end:?} end is already joined to a junction");
            //the pipe's faces next to the junction are first order, with stencils clamped as at a flat end
            assert!(pipe.cell_count >= 4, "junction {j}: pipe {id} needs at least 4 cells, not {}", pipe.cell_count);
            assert!(direction.is_finite() && direction.length() > 0.0, "junction {j}: branch {k} needs a nonzero direction");
            pipe.junction_slot[e] = (j * MAX_BRANCHES + k) as u32;
            let area = std::f32::consts::PI / 4.0 * pipe.inner_diameter * pipe.inner_diameter;
            let normal = direction.normalize();
            def.branches[k] = BranchDef {
                normal,
                area,
                end_cell: pipe.start_index + GHOSTS + if e == 0 { 0 } else { pipe.cell_count - 1 },
                sign: if e == 0 { 1.0 } else { -1.0 },
            };
            def.wall += area * normal;
            end_volumes += area * pipe.dx;
        }
        def.volume = 0.5 * end_volumes;
        self.junctions.push(def);
        JunctionId(j)
    }

    ///Panics if a Boundary::Junction end hasn't been joined to a junction
    fn check(&self) {
        for (i, pipe) in self.pipes.iter().enumerate() {
            for (e, end) in [End::Left, End::Right].iter().enumerate() {
                assert!(
                    pipe.boundaries[e] != Boundary::Junction.code() || pipe.junction_slot[e] != NO_JUNCTION,
                    "pipe {i}'s {end:?} end is Boundary::Junction, but no add_junction joins it"
                );
            }
        }
    }

    ///The junctions for the shader
    fn junction_defs(&self) -> JunctionDefs {
        let mut junctions = self.junctions.clone();
        if junctions.is_empty() {
            junctions.push(JunctionDef::default());
        }
        JunctionDefs { count: self.junctions.len() as u32, junctions: junctions.into_boxed_slice() }
    }
}

fn main() {
    let mut network = Network::default();
    //add sod's problem pipe in different resolutions, with wall friction and heat transfer; left is sea-level air, in kg/m^3, m/s and Pa, with Sod's 8:1 density and 10:1 pressure ratios.
    //Mild steel tube, 23 mm outside and 1.5 mm wall (20 mm bore), oxidised surface, wall at 20 C
    network.add_pipe(
        0.023,
        0.0015,
        5000,
        1.0,
        0.045e-3, //commercial steel
        Material::MildSteel,
        0.8,
        293.15,
        Vec3::new(1.225, 0.0, 101325.0),
        Vec3::new(0.153125, 0.0, 10132.5),
        Boundary::Transmissive,
        Boundary::Transmissive
    );

    network.add_pipe(
        0.023,
        0.0015,
        2500,
        1.0,
        0.045e-3, //commercial steel
        Material::MildSteel,
        0.8,
        293.15,
        Vec3::new(1.225, 0.0, 101325.0),
        Vec3::new(0.153125, 0.0, 10132.5),
        Boundary::Transmissive,
        Boundary::Transmissive
    );

    network.add_pipe(
        0.023,
        0.0015,
        1000,
        1.0,
        0.045e-3, //commercial steel
        Material::MildSteel,
        0.8,
        293.15,
        Vec3::new(1.225, 0.0, 101325.0),
        Vec3::new(0.153125, 0.0, 10132.5),
        Boundary::Transmissive,
        Boundary::Transmissive
    );

    //A T junction: give the joined ends Boundary::Junction, then list each pipe, its end at the
    //junction and the direction from the junction into it. For example:
    //  let inlet = network.add_pipe(..., Boundary::Transmissive, Boundary::Junction);
    //  let run = network.add_pipe(..., Boundary::Junction, Boundary::Transmissive);
    //  let branch = network.add_pipe(..., Boundary::Junction, Boundary::Closed);
    //  network.add_junction(
    //      &[(inlet, End::Right, Vec3::NEG_X), (run, End::Left, Vec3::X), (branch, End::Left, Vec3::NEG_Y)],
    //      1.225, Vec3::ZERO, 101325.0, //starting density, velocity and pressure
    //  );

    let mut compute =
        ComputeShaderPlugin::new(SHADER_PATH).init_pass("init", Workgroups::over::<States1>());
    network.check();
    let junction_defs = network.junction_defs();
    let junction_count = network.junctions.len() as u32;

    //Two passes per step: third-order SSP Runge-Kutta stages 1 and 2 (u2 into States2), then stage 3
    //(into States1). Each also writes the ghosts of the cells it makes, and rk_stage_3 makes the next
    //step's dt, which rk_stage_12 finalizes (see dt_slots in the shader)
    let tiles = Workgroups::exact(uvec3(network.total_cells.div_ceil(TILE), 1, 1));
    //with junctions, a third pass between them finishes the junctions' Runge-Kutta stages
    //(see junction_stage_23 in the shader)
    let junction_groups = Workgroups::exact(uvec3(junction_count, 1, 1));
    for _ in 0..SUBSTEPS {
        compute = compute.pass("rk_stage_12", tiles.clone());
        if junction_count > 0 {
            compute = compute.pass("junction_stage_23", junction_groups.clone());
        }
        compute = compute.pass("rk_stage_3", tiles.clone());
    }

    App::new()
        //make it headless
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    close_when_requested: false,
                    ..Default::default()
                })
                .disable::<WinitPlugin>(),
            //Uncapped calculation rate
            ScheduleRunnerPlugin::run_loop(Duration::ZERO),
        ))
        //set up compute shaders
        .add_plugins(compute)
        //buffers
        //group 0
        .register_gpu_buffer::<States1, CellData>(0, 0, network.total_cells)
        .read_back_gpu_buffer::<States1, CellData>(ReadbackMode::OnRequest)
        .register_gpu_buffer::<States2, CellData>(0, 1, network.total_cells)
        .register_gpu_buffer::<DtSlots, u32>(0, 2, 2)
        .register_gpu_buffer::<Partials, f32>(0, 3, 2)
        //at least one entry, as a binding can't be empty
        .register_gpu_buffer::<Junctions, JunctionWork>(0, 4, junction_count.max(1))
        .read_back_gpu_buffer::<Junctions, JunctionWork>(ReadbackMode::OnRequest)
        //group 1
        .register_storage_buffer::<Params>(1, 0, false)
        .insert_resource(Params {
            courant: COURANT,
            t_max: T_MAX,
            total_cells: network.total_cells,
            pipes: network.pipes.into_boxed_slice(),
            atmos_p: 101325.0,
            atmos_T: 20.0
        })
        .register_gpu_buffer::<TimeBuffer, f32>(1, 1, 4)
        .read_back_gpu_buffer::<TimeBuffer, f32>(ReadbackMode::EveryFrame)
        .register_storage_buffer::<JunctionDefs>(1, 2, false)
        .insert_resource(junction_defs)
        //.read_back_gpu_buffer::<Partials, f32>(ReadbackMode::EveryFrame)
        //systems
        .add_systems(Update, stop_simulation)
        .insert_resource(TimeData {
            done: false,
            timer: Instant::now(),
        })
        .run();
}

//stops the simulation once the time limit has been reached
fn stop_simulation(
    total_time: Res<GpuReadback<TimeBuffer, f32>>,
    states1: Res<GpuReadback<States1, CellData>>,
    junction_states: Res<GpuReadback<Junctions, JunctionWork>>,
    mut time_data: ResMut<TimeData>,
    params: Res<Params>,
    junction_defs: Res<JunctionDefs>
) {
    if time_data.done {
        if states1.is_changed() || junction_states.is_changed() {
            if let (Some(data), Some(junction_data)) = (states1.latest(), junction_states.latest()) {
                println!("Data retrieved!");

                //pack data into pipes;
                let mut pipe_data: Vec<Vec<Vec3>> = Vec::new();
                for pipe in params.pipes.iter() { //don't include ghost cells
                    let start = (pipe.start_index + GHOSTS) as usize;
                    let end = start + pipe.cell_count as usize - 1;
                    pipe_data.push(data[start..=end]
                        .iter()
                        .map(|cell| {
                                let rho = cell.q1;
                                let u = cell.q2 / rho;
                                let p = (GAMMA - 1.0) * (cell.q3 - 0.5 * rho * u * u);
                                Vec3::new(rho, u, p)
                        })
                        .collect()
                    );
                }

                //junction states: density, velocity, pressure
                let _junction_data: Vec<(f32, Vec3, f32)> = junction_data[..junction_defs.count as usize]
                    .iter()
                    .map(|junction| {
                        let q = &junction.state;
                        let velocity = q.momentum / q.mass;
                        (q.mass, velocity, (GAMMA - 1.0) * (q.energy - 0.5 * q.mass * velocity.length_squared()))
                    })
                    .collect();

                std::process::exit(0);
            } else {
                println!("Waiting for results.");
            }
        }
    } else if let Some(time) = total_time.latest() {
        if time[3] != 0.0 {
            let elapsed = time_data.timer.elapsed();
            let frames = time[1];
            println!("Elapsed time: {:.2?}", elapsed);
            println!("Average frame time: {:.6?}", elapsed / (frames as u32).max(1));
            println!("Average fps: {:.2?}", frames as f32 / elapsed.as_secs_f32());

            if time[2] != 0.0 {
                eprintln!("Error code: {}", time[2]);
            } else {
                println!("Finished at t = {} seconds in {} cycles", time[0], time[1]);
            }
            time_data.done = true;
            //the solution is always in States1 between steps
            states1.request();
            junction_states.request();
        }
    }
}
