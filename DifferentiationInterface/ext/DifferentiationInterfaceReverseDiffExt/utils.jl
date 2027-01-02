## Basis

# In nested differentiation, seeds are constants so they must not be tracked (ReverseDiff#45)
function DI.pre_basis(a::AbstractArray{<:TrackedReal{V}}) where {V}
    return DI.pre_basis(similar(a, V))
end

## Gradient
DI.overloaded_input_type(prep::ReverseDiffGradientPrep) = typeof(prep.config.input)

## Jacobian
DI.overloaded_input_type(prep::ReverseDiffOneArgJacobianPrep) = typeof(prep.config.input)
DI.overloaded_input_type(prep::ReverseDiffTwoArgJacobianPrep) = typeof(prep.config.input)
