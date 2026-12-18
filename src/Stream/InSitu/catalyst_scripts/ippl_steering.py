"""Create the simulation-side ParaView source used to return scalar steering edits."""
from paraview.simple import CreateSteerableParameters


def create_scalar_controls():
    proxy = CreateSteerableParameters(
        steerable_proxy_type_name="SteerableParameters_SCALARS",
        steerable_proxy_registration_name="SteeringParameters_SCALARS",
        result_mesh_name="steerable_channel_backward_all")
    if proxy is None:
        raise RuntimeError("Catalyst could not create the scalar steering proxy")
    hints = proxy.SMProxy.GetHints()
    if hints and hints.FindNestedElementByName("IPPLFixedScalarControls"):
        generator = proxy.GetClientSideObject()
        mappings = hints.FindNestedElementByName("CatalystInitializePropertiesWithMesh")
        for index in range(mappings.GetNumberOfNestedElements()):
            key = mappings.GetNestedElement(index).GetAttribute("name")
            prop = proxy.SMProxy.GetProperty(key)
            setter = (generator.SetTuple1Int if prop.IsA("vtkSMIntVectorProperty")
                      else generator.SetTuple1Double)

            def publish(property_, _event, set_tuple=setter, name="steerable_field_b_" + key):
                set_tuple(name, 0, property_.GetElement(0))

            prop.AddObserver("ModifiedEvent", publish)
            publish(prop, None)
    return proxy
