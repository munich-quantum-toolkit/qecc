import mqt.qecc.cococo.utils_routing as utils
from mqt.qecc.cococo import circuit_construction, layouts

layout_type = "triple"
m = 4
n = 4
factories = []
remove_edges = False
g, data_qubit_locs, factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
layout = dict(enumerate(data_qubit_locs))
t = 4  # mock because we have only cnots here in the example, but used later

q = len(data_qubit_locs)
j = 8
num_gates = q * 2
seed = 1
dag, pairs = circuit_construction.create_random_sequential_circuit_dag(
    j,
    q,
    num_gates,
    seed
)

terminal_pairs = layouts.translate_layout_circuit(pairs, layout)
#print("terminal pairs: ", terminal_pairs)

router = utils.BasicRouter(g, data_qubit_locs, factories, valid_path = "cc", t=t, metric = "exact", use_dag = True)
# each layer has disjoint logical support, however it doesn't guarantee that all those gates can be physically routed at the same time on the lattice
layers = router.split_layer_terminal_pairs(terminal_pairs)
vdp_layers, _ = router.find_total_vdp_layers_dyn(layers, data_qubit_locs, router.factory_times, layout, testing = True)


print("Len of schedule (standard): ", len(vdp_layers))

max_overlap = 5
router2 = utils.TeleportationRouter(g, data_qubit_locs, factories, valid_path="cc", t=t, metric="exact", use_dag=True, seed=1)
router2.find_total_fine_grained_vdp_dyn(layers, None, None, max_overlap = max_overlap, layout = layout, testing = True)
print("Len of schedule (fine grained): ", len(router2.routes_by_layer))

max_iters = 100
T_start = 100.0
T_end = 0.1
alpha = 0.95
t=4 #mock value for cnot circuit
radius = 10
k_lookahead = 5
metric = "exact"

steiner_init_type = "full_random"
jump_harvesting = True
stimtest = True

reduce_steiner = False
idle_move_type = "later"



router4 = utils.TeleportationRouter(g, data_qubit_locs, factories, valid_path="cc", t=t, metric="exact", use_dag = True, seed =  49218  )
schedule, _ = router4.optimize_layers(
        terminal_pairs,
        layout,
        max_iters,
        T_start,
        T_end,
        alpha,
        radius = radius,
        k_lookahead = k_lookahead,
        steiner_init_type = steiner_init_type,
        jump_harvesting = jump_harvesting,
        reduce_steiner = reduce_steiner,
        idle_move_type = idle_move_type,
        reduce_init_steiner = True,
        vdp_type = "fine",
        max_overlap = max_overlap,
        stimtest = True,
)

print("Len of schedule (fg+sa): ", len(schedule))
print("Reduction Delta: ", len(vdp_layers) - len(schedule))
