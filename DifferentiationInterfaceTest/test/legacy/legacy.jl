# Legacy generators of the sparse, complex, empty and allocation-free scenarios, copied
# unchanged from before their port, to check that the new generators cover the same calls.
# To be removed along with the legacy scenarios.
module LegacyOtherScenarios

using DifferentiationInterfaceTest:
    LegacyScenario,
    SECOND_ORDER,
    operator,
    mynnz,
    cachify,
    constantify,
    constantorcachify,
    num_to_num_scenarios,
    num_to_vec_scenarios_onearg,
    num_to_vec_scenarios_twoarg,
    arr_to_num_scenarios_onearg,
    vec_to_vec_scenarios_onearg,
    vec_to_vec_scenarios_twoarg
# LinearAlgebra is not a test dependency, so its names are taken from DIT
using DifferentiationInterfaceTest: Diagonal, I, dot
using SparseArrays: sparse, spdiagm

include("sparse.jl")
include("complex.jl")
include("empty.jl")
include("allocfree.jl")

end
