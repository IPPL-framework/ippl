"""Unit tests: independent output options, image filenames and output directories.

Exercise the production mesh setup with scalar/vector metadata and proxy doubles.
These tests need standard Python only; ParaView, MPI and rendering are not required.
"""

import ast
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import Mock


# CTest supplies IPPL's pipeline_default.py. Compile its actual function definitions
# in isolation so the tests can replace the ParaView calls with mocks.
PIPELINE_PATH = Path(sys.argv.pop(1))
SETUP_FUNCTION = next(
    node for node in ast.parse(PIPELINE_PATH.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "_setup_mesh_channels"
)
SETUP_CODE = compile(ast.Module(body=[SETUP_FUNCTION], type_ignores=[]), str(PIPELINE_PATH), "exec")
FILENAME_FUNCTION = next(
    node for node in ast.parse(PIPELINE_PATH.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "_field_png_filename"
)
FILENAME_CONTEXT = {}
exec(compile(ast.Module(body=[FILENAME_FUNCTION], type_ignores=[]), str(PIPELINE_PATH), "exec"),
     FILENAME_CONTEXT)
fieldPngFilename = FILENAME_CONTEXT["_field_png_filename"]
DIRECTORIES_FUNCTION = next(
    node for node in ast.parse(PIPELINE_PATH.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "_extract_output_directories"
)
DIRECTORIES_CONTEXT = {"os": os}
exec(compile(ast.Module(body=[DIRECTORIES_FUNCTION], type_ignores=[]), str(PIPELINE_PATH), "exec"),
     DIRECTORIES_CONTEXT)
extractOutputDirectories = DIRECTORIES_CONTEXT["_extract_output_directories"]


def arrayInfo(name, components):
    info = Mock()
    info.GetName.return_value = name
    info.GetNumberOfComponents.return_value = components
    return info


def arrayCollection(arrays):
    info = Mock()
    info.GetNumberOfArrays.return_value = len(arrays)
    info.GetArrayInformation.side_effect = lambda key: (
        arrays[key] if isinstance(key, int)
        else next((array for array in arrays if array.GetName() == key), None)
    )
    return info


class CatalystPipelineOptions(unittest.TestCase):
    def checkOptions(self, live, png):
        for channel in ("mesh", "particles/mesh"):
            with self.subTest(channel=channel):
                mesh = Mock()
                info = mesh.GetDataInformation.return_value
                info.GetCellDataInformation.return_value = arrayCollection([
                    arrayInfo("density", 1), arrayInfo("electric", 3),
                    arrayInfo("RankID", 1), arrayInfo("vtkGhostType", 1),
                ])
                info.GetPointDataInformation.return_value = arrayCollection([
                    arrayInfo("pointCharge", 1),
                ])
                liveView = object() if live else None
                context = {
                    "_pending_mesh": [(channel, mesh)], "live_view": liveView,
                    "png_enabled": png, "_filters": {},
                    "MergeBlocks": Mock(), "Show": Mock(), "_log": Mock(),
                    "print_info_": Mock(),
                    "_setup_sfield_view": Mock(return_value={"show_proxy": object()}),
                    "_setup_vfield_view": Mock(return_value={"show_proxy": object()}),
                }
                # Load only this function to keep the test independent of ParaView imports.
                exec(SETUP_CODE, context)
                context["_setup_mesh_channels"]()
                self.assertEqual(context["_pending_mesh"], [])
                self.assertEqual(context["MergeBlocks"].call_count, int(live))
                self.assertEqual(channel + "_merge" in context["_filters"], live)
                self.assertEqual(context["_setup_sfield_view"].call_count, 2 if png else 0)
                self.assertEqual(context["_setup_vfield_view"].call_count, 1 if png else 0)
                context["print_info_"].assert_not_called()
                if live:
                    context["Show"].assert_any_call(context["MergeBlocks"].return_value, liveView)
                else:
                    context["Show"].assert_not_called()
                if png:
                    self.assertEqual(
                        [call.args[2] for call in context["_setup_sfield_view"].call_args_list],
                        ["density", "pointCharge"],
                    )
                    self.assertEqual(context["_setup_vfield_view"].call_args.args[2], "electric")

    # _setup_mesh_channels() must skip both the Live display and PNG setup.
    def testBothDisabled(self):
        self.checkOptions(live=False, png=False)

    # _setup_mesh_channels() must call Show() for Live and skip both PNG helpers.
    def testLiveWithoutPng(self):
        self.checkOptions(live=True, png=False)

    # _setup_mesh_channels() must set up scalar and vector PNG views without a Live display.
    def testPngWithoutLive(self):
        self.checkOptions(live=False, png=True)

    # _setup_mesh_channels() must show the merged mesh and prepare both kinds of PNG view.
    def testLiveWithPng(self):
        self.checkOptions(live=True, png=True)

    # _field_png_filename() must include the channel, array, field type, timestep and camera.
    def testFieldNamesIncludeChannelAndArray(self):
        self.assertEqual(
            fieldPngFilename("penning_mesh", "density", "ScalarField"),
            "penning_mesh_density_ScalarField_{timestep:06d}{camera}.png",
        )
        self.assertEqual(
            fieldPngFilename("penning_mesh", "electrostatic", "VectorField"),
            "penning_mesh_electrostatic_VectorField_{timestep:06d}{camera}.png",
        )

    # _field_png_filename() must distinguish channels and replace the slash in a nested name.
    def testRepeatedFieldNamesOnDifferentChannels(self):
        channels = ("meshA", "meshB", "particles/mesh")
        names = {fieldPngFilename(channel, "electric", "VectorField") for channel in channels}
        self.assertEqual(len(names), len(channels))
        self.assertIn("particles_mesh_electric_VectorField_{timestep:06d}{camera}.png", names)

    # _field_png_filename() must keep distinct electric and magnetic field names.
    def testDifferentVectorArraysKeepTheirNames(self):
        arrays = ("electric", "magnetic")
        names = {fieldPngFilename("mesh", name, "VectorField") for name in arrays}
        self.assertEqual(len(names), len(arrays))
        for name in arrays:
            self.assertIn(f"mesh_{name}_VectorField_" + "{timestep:06d}{camera}.png", names)


    # _extract_output_directories() must default to separate VTK and PNG folders under ./catalyst.
    def testDefaultDirectoriesNeedNoExperimentName(self):
        for value in (None, ""):
            with self.subTest(value=value):
                self.assertEqual(extractOutputDirectories(value),
                                 (os.path.abspath("catalyst"), "vtk_extracts", "png_extracts"))

    # _extract_output_directories() must preserve an absolute VTK path containing spaces.
    def testAbsoluteVtkDirectoryIsPreserved(self):
        directory = os.path.abspath(os.path.join("output with spaces", "vtk_results"))
        self.assertEqual(extractOutputDirectories(directory),
                         (os.path.dirname(directory), "vtk_results", "png_extracts"))

    # _extract_output_directories() must resolve a relative VTK path from the run directory.
    def testRelativeOutputDirectory(self):
        directory = os.path.join("relative-output", "vtk_extracts")
        self.assertEqual(extractOutputDirectories(directory),
                         (os.path.abspath("relative-output"), "vtk_extracts", "png_extracts"))

    # _extract_output_directories() must reject png_extracts as the VTK directory.
    def testConflictingDirectoryIsRejected(self):
        with self.assertRaisesRegex(ValueError, "must be different"):
            extractOutputDirectories(os.path.join("output", "png_extracts"))

    # create_VTPD_extractor() and create_VTM_extractor() must put both writers under vtk_extracts.
    def testVtkWritersUseVtkDirectory(self):
        functions = [node for node in ast.parse(PIPELINE_PATH.read_text()).body
                     if isinstance(node, ast.FunctionDef)
                     and node.name in ("create_VTPD_extractor", "create_VTM_extractor")]
        context = {"os": os, "vtkOutputSubdirectory": "vtk_extracts",
                   "CreateExtractor": Mock(side_effect=lambda *args, **kwargs: Mock())}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(PIPELINE_PATH), "exec"), context)
        mesh = context["create_VTPD_extractor"]("parent/mesh", object())
        self.assertEqual(mesh.Writer.FileName,
                         os.path.join("vtk_extracts", "ippl_parent_mesh_{timestep:06d}.vtpd"))
        particles = context["create_VTM_extractor"]("ions", object())
        self.assertEqual(particles.Writer.FileName,
                         os.path.join("vtk_extracts", "ippl_ions_{timestep:06d}.vtpc"))


if __name__ == "__main__":
    unittest.main()
