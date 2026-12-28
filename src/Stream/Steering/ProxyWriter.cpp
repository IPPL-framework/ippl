#include "ProxyWriter.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ippl {

    // -------------------------------- Initialization ---------------------------------

    void ProxyWriter::initialize(std::filesystem::path xmlOutputPath,
                                 const std::string& configYamlPath, bool loadDefaultConfig) {
        outPath_m = std::move(xmlOutputPath);
        channels_m.clear();
        arrayInitialSize_m.clear();
        labelScalarCfg_m.clear();
        labelVectorCfg_m.clear();
        hasConfig_m = false;
        resetStreams();
        if (!configYamlPath.empty()) {
            loadConfigFromYamlFile(configYamlPath);
        } else if (loadDefaultConfig) {
            // Attempt to load default config from the output folder.
            std::filesystem::path baseDir       = outPath_m.parent_path();
            std::filesystem::path configDefault = baseDir / "proxy_default_config.yaml";
            if (std::filesystem::exists(configDefault)) {
                loadConfigFromYamlFile(configDefault.string());
            }
        }
    }

    // --------------------------------- Inclusions ------------------------------------

    void ProxyWriter::includeBool(const std::string& label, bool defaultValue) {
        Channel ch;
        ch.label   = label;
        ch.isArray = false;
        {
            std::string work = label;
            if (work.rfind("array:", 0) == 0) {
                ch.isArray = true;
                work       = work.substr(6);
            }
            ch.propertyName = work;
            auto dp         = work.find('.');
            if (dp != std::string::npos)
                ch.ns = work.substr(0, dp);
            else
                ch.ns = work;
        }
        ch.defaultValue = defaultValue ? 1 : 0;
        ch.isVector     = false;
        ch.isBool       = true;
        ch.vecDim       = 1;
        channels_m.emplace_back(std::move(ch));
    }

    void ProxyWriter::includeButton(const std::string& label) {
        Channel ch;
        ch.label   = label;
        ch.isArray = false;
        {
            std::string work = label;
            if (work.rfind("array:", 0) == 0) {
                ch.isArray = true;
                work       = work.substr(6);
            }
            ch.propertyName = work;
            auto dp         = work.find('.');
            if (dp != std::string::npos)
                ch.ns = work.substr(0, dp);
            else
                ch.ns = work;
        }
        ch.defaultValue = 0.0;
        ch.isVector     = false;
        ch.isBool       = false;
        ch.isButton     = true;
        ch.vecDim       = 1;
        channels_m.emplace_back(std::move(ch));
    }

    void ProxyWriter::includeEnum(const std::string& label,
                                  const std::vector<std::pair<std::string, int>>& entries,
                                  int defaultValue) {
        Channel ch;
        ch.label   = label;
        ch.isArray = false;
        {
            std::string work = label;
            if (work.rfind("array:", 0) == 0) {
                ch.isArray = true;
                work       = work.substr(6);
            }
            ch.propertyName = work;
            auto dp         = work.find('.');
            if (dp != std::string::npos)
                ch.ns = work.substr(0, dp);
            else
                ch.ns = work;
        }
        ch.isEnum      = true;
        ch.defaultInt  = defaultValue;
        ch.vecDim      = 1;
        ch.enumEntries = entries;
        channels_m.emplace_back(std::move(ch));
    }

    // ------------------------------- Produce (XML) -----------------------------------

    // bool ProxyWriter::produce() {
    //   resetStreams();

    //   // Header
    //   header_m << "<ServerManagerConfiguration>\n\n";

    //   // Sources group with one SourceProxy per channel
    //   sources_m << "    <ProxyGroup name='sources'>\n";
    //   for (const auto& ch : channels_m) {
    //     appendSourceProxy(ch);
    //   }
    //   sources_m << "    </ProxyGroup>\n\n";

    //   // Misc group with a single prototype used by PropertyCollection
    //   misc_m << "    <ProxyGroup name='misc'>\n";
    //   appendPrototype();
    //   misc_m << "    </ProxyGroup>\n";

    //   footer_m << "</ServerManagerConfiguration>\n";

    //   // Stitch everything into a single buffer
    //   std::ostringstream full;
    //   full << header_m.str() << sources_m.str() << misc_m.str() << footer_m.str();

    //   // Ensure directory exists and write file
    //   std::error_code ec;
    //   std::filesystem::create_directories(outPath_m.parent_path(), ec);
    //   std::ofstream ofs(outPath_m);
    //   if (!ofs) return false;
    //   ofs << full.str();
    //   ofs.close();
    //   return ofs.good();
    // }

    bool ProxyWriter::produceUnified(const std::string& unifiedProxyName,
                                     const std::string& unifiedGroupLabel,
                                     const ScalarControls& scalarLabels) {
        resetStreams();
        if (!scalarLabels.empty()
            && (scalarLabels.size() != channels_m.size()
                || std::any_of(channels_m.begin(), channels_m.end(), [&](const Channel& ch) {
                       return ch.isArray || ch.isEnum || ch.isVector
                              || !scalarLabels.contains(ch.label);
                   })))
            return false;

        // Header
        header_m << "<ServerManagerConfiguration>\n\n";

        sources_m << "    <ProxyGroup name='sources'>\n";
        // Split channels into singles and arrays grouped by namespace
        std::map<std::string, std::vector<const Channel*>> arraysByNs;
        for (const auto& ch : channels_m) {
            if (!ch.isArray)
                continue;
            arraysByNs[ch.ns].push_back(&ch);
        }

        // Unified SCALARS (non-array)
        appendUnifiedSourceProxy(unifiedProxyName, unifiedGroupLabel, scalarLabels);

        // Per-array sources
        for (const auto& kv : arraysByNs) {
            appendArraySourceProxy(kv.first, kv.second);
        }
        sources_m << "    </ProxyGroup>\n\n";

        if (scalarLabels.empty()) {
            misc_m << "    <ProxyGroup name='misc'>\n";
            appendPrototype();
            misc_m << "    </ProxyGroup>\n";
        }

        footer_m << "</ServerManagerConfiguration>\n";

        // Compose full XML
        std::ostringstream full;
        full << header_m.str() << sources_m.str() << misc_m.str() << footer_m.str();

        std::error_code ec;
        if (!outPath_m.parent_path().empty()) {
            std::filesystem::create_directories(outPath_m.parent_path(), ec);
            if (ec)
                return false;
        }
        std::ofstream ofs(outPath_m);
        if (!ofs)
            return false;
        ofs << full.str();
        ofs.close();
        return ofs.good();
    }

    // ---------------------------- Internal XML builders ------------------------------

    void ProxyWriter::resetStreams() {
        header_m.str("");
        header_m.clear();
        sources_m.str("");
        sources_m.clear();
        sources_m.precision(std::numeric_limits<double>::max_digits10);
        misc_m.precision(std::numeric_limits<double>::max_digits10);
        misc_m.str("");
        misc_m.clear();
        footer_m.str("");
        footer_m.clear();
    }

    // void ProxyWriter::appendSourceProxy(const Channel& ch) {
    //   const std::string& L = ch.label;
    //   sources_m << "        <SourceProxy class='vtkSteeringDataGenerator'
    //   name='SteerableParameters_" << L << "'>\n"
    //            << "            <IntVectorProperty name='PartitionType' command='SetPartitionType'
    //            number_of_elements='1' default_values='1' panel_visibility='never'>\n"
    //            << "            </IntVectorProperty>\n\n"
    //            << "            <IntVectorProperty name='FieldAssociation'
    //            command='SetFieldAssociation' number_of_elements='1' default_values='0'
    //            panel_visibility='never'>\n"
    //            << "            </IntVectorProperty>\n\n"
    //            << "            <DoubleVectorProperty name='scaleFactor'\n"
    //            << "                                  command='SetTuple1Double'\n"
    //            << "                                  clean_command='Clear'\n"
    //            << "                                  use_index='1'\n"
    //            << "                                  initial_string='steerable_field_b_" << L <<
    //            "'\n"
    //            << "                                  number_of_elements_per_command='1'\n"
    //            << "                                  repeat_command='1'\n"
    //            << "                                  panel_widget='DoubleRange'>\n";
    //   // Per requirements: no DoubleRangeDomain in the SOURCE section
    //   sources_m << "            </DoubleVectorProperty>\n\n";
    //   if(!ch.isBool){
    //     sources_m << "            <PropertyGroup label='SteerableParameters'
    //     panel_widget='PropertyCollection'>\n";
    //   }
    //   sources_m << "                <Hints>\n"
    //            << "                  <PropertyCollectionWidgetPrototype group='misc'
    //            name='SteerableParametersPrototype' />\n"
    //            << "                </Hints>\n"
    //            << "            </PropertyGroup>\n\n"
    //            << "            <Hints>\n"
    //            << "              <CatalystInitializePropertiesWithMesh
    //            mesh='steerable_channel_0D_mesh'>\n"
    //            << "                <Property name='scaleFactor' association='point'
    //            array='steerable_field_f_" << L << "' />\n"
    //            << "              </CatalystInitializePropertiesWithMesh>\n"
    //            << "            </Hints>\n"
    //            << "        </SourceProxy>\n\n";
    // }

    void ProxyWriter::appendPrototype() {
        // Prototype for numeric steerables (scalars and vectors)
        misc_m << "      <Proxy name='SteerableNumericsPrototype' label=' "
                  "Numerics-Collective-Prototype (do not cancel [x] or add new [+]!!)'> \n";
        for (const auto& ch : channels_m) {
            if (ch.isBool || ch.isButton || ch.isEnum)
                continue;
            if (ch.isArray)
                continue;
            if (ch.propertyName.find('.') != std::string::npos)
                continue;
            if (ch.isVector) {
                const double d0 = ch.hasVectorRanges ? ch.vecDefaults[0] : ch.defaultValue;
                const double d1 = ch.hasVectorRanges ? ch.vecDefaults[1] : ch.defaultValue;
                const double d2 = ch.hasVectorRanges ? ch.vecDefaults[2] : ch.defaultValue;
                unsigned dim    = ch.vecDim;
                std::string def;
                if (ch.isInteger) {
                    int i0 = static_cast<int>(d0);
                    int i1 = static_cast<int>(d1);
                    int i2 = static_cast<int>(d2);
                    if (dim == 1)
                        def = std::to_string(i0);
                    else if (dim == 2)
                        def = (std::to_string(i0) + " " + std::to_string(i1));
                    else
                        def = (std::to_string(i0) + " " + std::to_string(i1) + " "
                               + std::to_string(i2));
                    misc_m << "        <IntVectorProperty name='vec" << dim << "_" << ch.label
                           << "' label='" << ch.label << "' number_of_elements='" << dim
                           << "' default_values='" << def << "'>\n";
                    // Include IntRangeDomain only if config defines ranges for this label
                    auto itIV = labelVectorCfg_m.find(ch.label);
                    if (itIV != labelVectorCfg_m.end() && itIV->second.has) {
                        const VectorCfg& vc = itIV->second;
                        int mn = static_cast<int>(vc.uniform ? vc.umin : vc.comp[0].min);
                        int mx = static_cast<int>(vc.uniform ? vc.umax : vc.comp[0].max);
                        misc_m << "          <IntRangeDomain name='range' min='" << mn << "' max='"
                               << mx << "'/>\n";
                    }
                    misc_m << "        </IntVectorProperty>\n";
                } else {
                    if (dim == 1)
                        def = std::to_string(d0);
                    else if (dim == 2)
                        def = (std::to_string(d0) + " " + std::to_string(d1));
                    else
                        def = (std::to_string(d0) + " " + std::to_string(d1) + " "
                               + std::to_string(d2));
                    misc_m << "        <DoubleVectorProperty name='vec" << dim << "_" << ch.label
                           << "' label='" << ch.label << "' number_of_elements='" << dim
                           << "' default_values='" << def << "'>\n";
                    // Prefer vector ranges; fallback to scalar ranges if present for this label
                    double vminOut;
                    double vmaxOut;
                    bool haveRange = false;
                    auto itV       = labelVectorCfg_m.find(ch.label);
                    if (itV != labelVectorCfg_m.end() && itV->second.has) {
                        const VectorCfg& vc = itV->second;
                        if (vc.uniform) {
                            vminOut   = vc.umin;
                            vmaxOut   = vc.umax;
                            haveRange = true;
                        } else {
                            for (int i = 0; i < 3; i++)
                                if (vc.comp[i].has) {
                                    vminOut   = vc.comp[i].min;
                                    vmaxOut   = vc.comp[i].max;
                                    haveRange = true;
                                    break;
                                }
                        }
                    } else {
                        auto itS = labelScalarCfg_m.find(ch.label);
                        if (itS != labelScalarCfg_m.end() && itS->second.has) {
                            vminOut   = itS->second.min;
                            vmaxOut   = itS->second.max;
                            haveRange = true;
                        }
                    }
                    if (haveRange) {
                        misc_m << "          <DoubleRangeDomain name='range' min='" << vminOut
                               << "' max='" << vmaxOut << "'/>\n";
                    }
                    misc_m << "        </DoubleVectorProperty>\n";
                }
                if (!ch.isInteger && dim == 3) {
                    misc_m << "          <Hints>\n";
                    misc_m << "            <ShowComponentLabels>\n";
                    misc_m << "              <ComponentLabel component='0' label='X'/>\n";
                    misc_m << "              <ComponentLabel component='1' label='Y'/>\n";
                    misc_m << "              <ComponentLabel component='2' label='Z'/>\n";
                    misc_m << "            </ShowComponentLabels>\n";
                    misc_m << "          </Hints>\n";
                }
            } else {
                const double sdef = ch.defaultValue;
                if (ch.isInteger) {
                    misc_m << "        <IntVectorProperty name='scaleFactor_" << ch.label
                           << "' label='" << ch.label << "' number_of_elements='1' default_values='"
                           << static_cast<int>(sdef) << "'>\n";
                    // Include IntRangeDomain only if config defines ranges for this label
                    auto itIS = labelScalarCfg_m.find(ch.label);
                    if (itIS != labelScalarCfg_m.end() && itIS->second.has) {
                        misc_m << "          <IntRangeDomain name='range' min='"
                               << static_cast<int>(itIS->second.min) << "' max='"
                               << static_cast<int>(itIS->second.max) << "'/>\n";
                    }
                    misc_m << "        </IntVectorProperty>\n";
                } else {
                    misc_m << "        <DoubleVectorProperty name='scaleFactor_" << ch.label
                           << "' label='" << ch.label << "' number_of_elements='1' default_values='"
                           << sdef << "'>\n";
                    // Include DoubleRangeDomain only if config defines ranges for this specific
                    // label
                    auto itS = labelScalarCfg_m.find(ch.label);
                    if (itS != labelScalarCfg_m.end() && itS->second.has) {
                        misc_m << "          <DoubleRangeDomain name='range' min='"
                               << itS->second.min << "' max='" << itS->second.max << "'/>\n";
                    }
                    misc_m << "        </DoubleVectorProperty>\n";
                }
            }
        }
        misc_m << "      </Proxy>\n\n";

        // Prototype for enum steerables
        misc_m << "      <Proxy name='SteerableEnumsPrototype' label='Enums-Collective-Prototype "
                  "(do not cancel [x] or add new [+]!!)'>\n";
        for (const auto& ch : channels_m) {
            if (!ch.isEnum || ch.enumEntries.empty())
                continue;
            if (ch.propertyName.find('.') != std::string::npos)
                continue;
            misc_m << "        <IntVectorProperty name='PrototypeEnum_" << ch.label << "' label='"
                   << ch.label << "' number_of_elements='1' default_values='" << ch.defaultInt
                   << "' immediate_apply='1'>\n";
            misc_m << "          <EnumerationDomain name='enum'>\n";
            for (const auto& [text, val] : ch.enumEntries) {
                misc_m << "            <Entry text='" << text << "' value='" << val << "'/>\n";
            }
            misc_m << "          </EnumerationDomain>\n";
            misc_m << "        </IntVectorProperty>\n";
        }
        misc_m << "      </Proxy>\n";

        // Prototypes per struct namespace for single (non-array) members (numeric / bool / enum /
        // button) For each ns where channels contain 'ns.member' and not isArray, create a
        // prototype named '<ns>Prototype'
        {
            std::map<std::string, std::vector<const Channel*>> structMembers;
            for (const auto& ch : channels_m) {
                if (ch.isArray)
                    continue;  // singles only
                // include numerics, bools, enums, and buttons
                // detect 'ns.member'
                auto pos = ch.propertyName.find('.');
                if (pos == std::string::npos)
                    continue;
                structMembers[ch.ns].push_back(&ch);
            }
            for (const auto& kv : structMembers) {
                const std::string& ns = kv.first;
                const auto& mems      = kv.second;
                misc_m << "      <Proxy name='" << ns << "Prototype' label='" << ns << "'>\n";
                for (const Channel* c : mems) {
                    // member name after dot
                    std::string member = c->propertyName.substr(c->propertyName.find('.') + 1);
                    if (c->isButton || c->isBool) {
                        // Buttons and bools as checkbox
                        misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                               << "' label='" << member
                               << "' number_of_elements='1' default_values='"
                               << (c->defaultValue != 0.0 ? 1 : 0) << "'>\n";
                        misc_m << "          <BooleanDomain name='bool'/>\n";
                        misc_m << "        </IntVectorProperty>\n";
                    } else if (c->isEnum) {
                        misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                               << "' label='" << member
                               << "' number_of_elements='1' default_values='" << c->defaultInt
                               << "'>\n";
                        misc_m << "          <EnumerationDomain name='enum'>\n";
                        for (const auto& ev : c->enumEntries) {
                            misc_m << "            <Entry text='" << ev.first << "' value='"
                                   << ev.second << "'/>\n";
                        }
                        misc_m << "          </EnumerationDomain>\n";
                        misc_m << "        </IntVectorProperty>\n";
                    } else if (c->isVector) {
                        const double d0 = c->hasVectorRanges ? c->vecDefaults[0] : c->defaultValue;
                        const double d1 = c->hasVectorRanges ? c->vecDefaults[1] : c->defaultValue;
                        const double d2 = c->hasVectorRanges ? c->vecDefaults[2] : c->defaultValue;
                        unsigned dim    = c->vecDim;
                        std::string def =
                            (dim == 1   ? std::to_string(d0)
                             : dim == 2 ? (std::to_string(d0) + " " + std::to_string(d1))
                                        : (std::to_string(d0) + " " + std::to_string(d1) + " "
                                           + std::to_string(d2)));
                        if (c->isInteger) {
                            misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member << "' number_of_elements='" << dim
                                   << "' default_values='" << def << "'>\n";
                            // Add IntRangeDomain only if config provides a range for this label
                            auto itIV = labelVectorCfg_m.find(c->label);
                            if (itIV != labelVectorCfg_m.end() && itIV->second.has) {
                                const VectorCfg& vc = itIV->second;
                                int mn = static_cast<int>(vc.uniform ? vc.umin : vc.comp[0].min);
                                int mx = static_cast<int>(vc.uniform ? vc.umax : vc.comp[0].max);
                                misc_m << "          <IntRangeDomain name='range' min='" << mn
                                       << "' max='" << mx << "'/>\n";
                            }
                            misc_m << "        </IntVectorProperty>\n";
                        } else {
                            misc_m << "        <DoubleVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member << "' number_of_elements='" << dim
                                   << "' default_values='" << def << "'>\n";
                            // Only include range if provided in config
                            auto itV = labelVectorCfg_m.find(c->label);
                            if (itV != labelVectorCfg_m.end() && itV->second.has) {
                                double vmin = itV->second.uniform ? itV->second.umin
                                                                  : itV->second.comp[0].min;
                                double vmax = itV->second.uniform ? itV->second.umax
                                                                  : itV->second.comp[0].max;
                                misc_m << "          <DoubleRangeDomain name='range' min='" << vmin
                                       << "' max='" << vmax << "'/>\n";
                            }
                            misc_m << "        </DoubleVectorProperty>\n";
                        }
                    } else {
                        const double sdef = c->defaultValue;
                        if (c->isInteger) {
                            misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member
                                   << "' number_of_elements='1' default_values='"
                                   << static_cast<int>(sdef) << "'>\n";
                            // Only include range if provided in config
                            auto itIS = labelScalarCfg_m.find(c->label);
                            if (itIS != labelScalarCfg_m.end() && itIS->second.has) {
                                misc_m << "          <IntRangeDomain name='range' min='"
                                       << static_cast<int>(itIS->second.min) << "' max='"
                                       << static_cast<int>(itIS->second.max) << "'/>\n";
                            }
                            misc_m << "        </IntVectorProperty>\n";
                        } else {
                            misc_m << "        <DoubleVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member
                                   << "' number_of_elements='1' default_values='" << sdef << "'>\n";
                            auto itS = labelScalarCfg_m.find(c->label);
                            if (itS != labelScalarCfg_m.end() && itS->second.has) {
                                misc_m << "          <DoubleRangeDomain name='range' min='"
                                       << itS->second.min << "' max='" << itS->second.max
                                       << "'/>\n";
                            }
                            misc_m << "        </DoubleVectorProperty>\n";
                        }
                    }
                }
                misc_m << "      </Proxy>\n";
            }
        }

        // Prototypes per ARRAY namespace (for entries with labels starting with 'array:')
        // Create a prototype named '<ns>Prototype' that exposes members as 'ns:member'.
        {
            std::map<std::string, std::vector<const Channel*>> arrayMembers;
            for (const auto& ch : channels_m) {
                if (!ch.isArray)
                    continue;
                // Include numerics, bools, enums, and buttons in array prototypes
                auto pos = ch.propertyName.find('.');
                if (pos == std::string::npos)
                    continue;  // skip if no member part
                arrayMembers[ch.ns].push_back(&ch);
            }
            for (const auto& kv : arrayMembers) {
                const std::string& ns = kv.first;
                const auto& mems      = kv.second;
                misc_m << "      <Proxy name='" << ns << "Prototype' label='" << ns << "'>\n";
                for (const Channel* c : mems) {
                    std::string member = c->propertyName.substr(c->propertyName.find('.') + 1);
                    if (c->isButton || c->isBool) {
                        misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                               << "' label='" << member
                               << "' number_of_elements='1' default_values='"
                               << (c->defaultValue != 0.0 ? 1 : 0) << "'>\n";
                        misc_m << "          <BooleanDomain name='bool'/>\n";
                        misc_m << "        </IntVectorProperty>\n";
                    } else if (c->isEnum) {
                        misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                               << "' label='" << member
                               << "' number_of_elements='1' default_values='" << c->defaultInt
                               << "'>\n";
                        misc_m << "          <EnumerationDomain name='enum'>\n";
                        for (const auto& ev : c->enumEntries) {
                            misc_m << "            <Entry text='" << ev.first << "' value='"
                                   << ev.second << "'/>\n";
                        }
                        misc_m << "          </EnumerationDomain>\n";
                        misc_m << "        </IntVectorProperty>\n";
                    } else if (c->isVector) {
                        const double d0 = c->hasVectorRanges ? c->vecDefaults[0] : c->defaultValue;
                        const double d1 = c->hasVectorRanges ? c->vecDefaults[1] : c->defaultValue;
                        const double d2 = c->hasVectorRanges ? c->vecDefaults[2] : c->defaultValue;
                        unsigned dim    = c->vecDim;
                        std::string def;
                        if (c->isInteger) {
                            int i0 = static_cast<int>(d0);
                            int i1 = static_cast<int>(d1);
                            int i2 = static_cast<int>(d2);
                            if (dim == 1)
                                def = std::to_string(i0);
                            else if (dim == 2)
                                def = (std::to_string(i0) + " " + std::to_string(i1));
                            else
                                def = (std::to_string(i0) + " " + std::to_string(i1) + " "
                                       + std::to_string(i2));
                            misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member << "' number_of_elements='" << dim
                                   << "' default_values='" << def << "'>\n";
                            // Add IntRangeDomain only if config provides a range for this label
                            auto itIV = labelVectorCfg_m.find(c->label);
                            if (itIV != labelVectorCfg_m.end() && itIV->second.has) {
                                const VectorCfg& vc = itIV->second;
                                int mn = static_cast<int>(vc.uniform ? vc.umin : vc.comp[0].min);
                                int mx = static_cast<int>(vc.uniform ? vc.umax : vc.comp[0].max);
                                misc_m << "          <IntRangeDomain name='range' min='" << mn
                                       << "' max='" << mx << "'/>\n";
                            }
                            misc_m << "        </IntVectorProperty>\n";
                        } else {
                            if (dim == 1)
                                def = std::to_string(d0);
                            else if (dim == 2)
                                def = (std::to_string(d0) + " " + std::to_string(d1));
                            else
                                def = (std::to_string(d0) + " " + std::to_string(d1) + " "
                                       + std::to_string(d2));
                            misc_m << "        <DoubleVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member << "' number_of_elements='" << dim
                                   << "' default_values='" << def << "'>\n";
                            // Only include range if provided in config
                            auto itV = labelVectorCfg_m.find(c->label);
                            if (itV != labelVectorCfg_m.end() && itV->second.has) {
                                double vmin = itV->second.uniform ? itV->second.umin
                                                                  : itV->second.comp[0].min;
                                double vmax = itV->second.uniform ? itV->second.umax
                                                                  : itV->second.comp[0].max;
                                misc_m << "          <DoubleRangeDomain name='range' min='" << vmin
                                       << "' max='" << vmax << "'/>\n";
                            }
                            misc_m << "        </DoubleVectorProperty>\n";
                        }
                    } else {
                        const double sdef = c->defaultValue;
                        if (c->isInteger) {
                            misc_m << "        <IntVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member
                                   << "' number_of_elements='1' default_values='"
                                   << static_cast<int>(sdef) << "'>\n";
                            auto itIS = labelScalarCfg_m.find(c->label);
                            if (itIS != labelScalarCfg_m.end() && itIS->second.has) {
                                misc_m << "          <IntRangeDomain name='range' min='"
                                       << static_cast<int>(itIS->second.min) << "' max='"
                                       << static_cast<int>(itIS->second.max) << "'/>\n";
                            }
                            misc_m << "        </IntVectorProperty>\n";
                        } else {
                            misc_m << "        <DoubleVectorProperty name='" << ns << ":" << member
                                   << "' label='" << member
                                   << "' number_of_elements='1' default_values='" << sdef << "'>\n";
                            auto itS = labelScalarCfg_m.find(c->label);
                            if (itS != labelScalarCfg_m.end() && itS->second.has) {
                                misc_m << "          <DoubleRangeDomain name='range' min='"
                                       << itS->second.min << "' max='" << itS->second.max
                                       << "'/>\n";
                            }
                            misc_m << "        </DoubleVectorProperty>\n";
                        }
                    }
                }
                misc_m << "      </Proxy>\n";
            }
        }

        // Prototypes for ARRAY channels that are basic types (no struct member part)
        // Create one prototype per basic array namespace (ns == propertyName for these),
        // e.g., a prototype 'double_arrayPrototype' containing a single property 'double_array'.
        {
            std::map<std::string, const Channel*> basicByNs;
            for (const auto& ch : channels_m) {
                if (!ch.isArray)
                    continue;
                if (ch.propertyName.find('.') != std::string::npos)
                    continue;  // struct members handled above
                // For basic arrays, ns equals propertyName
                basicByNs[ch.ns] = &ch;
            }
            for (const auto& kv : basicByNs) {
                const std::string& ns = kv.first;
                const Channel* c      = kv.second;
                misc_m << "      <Proxy name='" << ns << "Prototype' label='" << ns << "'>\n";
                const std::string& name = ns;  // property name inside prototype
                if (c->isButton || c->isBool) {
                    misc_m << "        <IntVectorProperty name='" << name << "' label='" << name
                           << "' number_of_elements='1' default_values='"
                           << (c->defaultValue != 0.0 ? 1 : 0) << "'>\n";
                    misc_m << "          <BooleanDomain name='bool'/>\n";
                    misc_m << "        </IntVectorProperty>\n";
                } else if (c->isEnum) {
                    misc_m << "        <IntVectorProperty name='" << name << "' label='" << name
                           << "' number_of_elements='1' default_values='" << c->defaultInt
                           << "'>\n";
                    misc_m << "          <EnumerationDomain name='enum'>\n";
                    for (const auto& ev : c->enumEntries) {
                        misc_m << "            <Entry text='" << ev.first << "' value='"
                               << ev.second << "'/>\n";
                    }
                    misc_m << "          </EnumerationDomain>\n";
                    misc_m << "        </IntVectorProperty>\n";
                } else if (c->isVector) {
                    const double d0 = c->hasVectorRanges ? c->vecDefaults[0] : c->defaultValue;
                    const double d1 = c->hasVectorRanges ? c->vecDefaults[1] : c->defaultValue;
                    const double d2 = c->hasVectorRanges ? c->vecDefaults[2] : c->defaultValue;
                    unsigned dim    = c->vecDim;
                    std::string def;
                    if (c->isInteger) {
                        int i0 = static_cast<int>(d0);
                        int i1 = static_cast<int>(d1);
                        int i2 = static_cast<int>(d2);
                        if (dim == 1)
                            def = std::to_string(i0);
                        else if (dim == 2)
                            def = (std::to_string(i0) + " " + std::to_string(i1));
                        else
                            def = (std::to_string(i0) + " " + std::to_string(i1) + " "
                                   + std::to_string(i2));
                        misc_m << "        <IntVectorProperty name='" << name << "' label='" << name
                               << "' number_of_elements='" << dim << "' default_values='" << def
                               << "'>\n";
                        // Include IntRangeDomain only if config provides one for this array label
                        auto itIV = labelVectorCfg_m.find(name);
                        if (itIV != labelVectorCfg_m.end() && itIV->second.has) {
                            const VectorCfg& vc = itIV->second;
                            int mn = static_cast<int>(vc.uniform ? vc.umin : vc.comp[0].min);
                            int mx = static_cast<int>(vc.uniform ? vc.umax : vc.comp[0].max);
                            misc_m << "          <IntRangeDomain name='range' min='" << mn
                                   << "' max='" << mx << "'/>\n";
                        }
                        misc_m << "        </IntVectorProperty>\n";
                    } else {
                        if (dim == 1)
                            def = std::to_string(d0);
                        else if (dim == 2)
                            def = (std::to_string(d0) + " " + std::to_string(d1));
                        else
                            def = (std::to_string(d0) + " " + std::to_string(d1) + " "
                                   + std::to_string(d2));
                        misc_m << "        <DoubleVectorProperty name='" << name << "' label='"
                               << name << "' number_of_elements='" << dim << "' default_values='"
                               << def << "'>\n";
                        // Include a range ONLY if the config provides one for this label
                        auto itV = labelVectorCfg_m.find(name);
                        if (itV != labelVectorCfg_m.end() && itV->second.has) {
                            double vmin =
                                itV->second.uniform ? itV->second.umin : itV->second.comp[0].min;
                            double vmax =
                                itV->second.uniform ? itV->second.umax : itV->second.comp[0].max;
                            misc_m << "          <DoubleRangeDomain name='range' min='" << vmin
                                   << "' max='" << vmax << "'/>\n";
                        }
                        misc_m << "        </DoubleVectorProperty>\n";
                    }
                } else {
                    const double sdef = c->defaultValue;
                    if (c->isInteger) {
                        misc_m << "        <IntVectorProperty name='" << name << "' label='" << name
                               << "' number_of_elements='1' default_values='"
                               << static_cast<int>(sdef) << "'>\n";
                        // Include IntRangeDomain only if the config provides one for this array
                        // label
                        auto itIS = labelScalarCfg_m.find(name);
                        if (itIS != labelScalarCfg_m.end() && itIS->second.has) {
                            misc_m << "          <IntRangeDomain name='range' min='"
                                   << static_cast<int>(itIS->second.min) << "' max='"
                                   << static_cast<int>(itIS->second.max) << "'/>\n";
                        }
                        misc_m << "        </IntVectorProperty>\n";
                    } else {
                        misc_m << "        <DoubleVectorProperty name='" << name << "' label='"
                               << name << "' number_of_elements='1' default_values='" << sdef
                               << "'>\n";
                        // Include a range ONLY if the config provides one for this label
                        auto itS = labelScalarCfg_m.find(name);
                        if (itS != labelScalarCfg_m.end() && itS->second.has) {
                            misc_m << "          <DoubleRangeDomain name='range' min='"
                                   << itS->second.min << "' max='" << itS->second.max << "'/>\n";
                        }
                        misc_m << "        </DoubleVectorProperty>\n";
                    }
                }
                misc_m << "      </Proxy>\n";
            }
        }
    }

    namespace {
        std::string escapeXml(const std::string& value) {
            std::string escaped;
            for (char c : value) {
                switch (c) {
                    case '&':
                        escaped += "&amp;";
                        break;
                    case '<':
                        escaped += "&lt;";
                        break;
                    case '>':
                        escaped += "&gt;";
                        break;
                    case '\'':
                        escaped += "&apos;";
                        break;
                    default:
                        escaped += c;
                }
            }
            return escaped;
        }
    }  // namespace

    void ProxyWriter::appendUnifiedSourceProxy(const std::string& proxyName,
                                               const std::string& groupLabel,
                                               const ScalarControls& scalarLabels) {
        (void)groupLabel;  // currently unused in XML
        sources_m
            << "        <SourceProxy class='vtkSteeringDataGenerator' name='" << proxyName << "'>\n"
            << "            <IntVectorProperty name='PartitionType' command='SetPartitionType' "
               "number_of_elements='1' default_values='1' panel_visibility='never'>\n"
            << "            </IntVectorProperty>\n\n"
            << "            <IntVectorProperty name='FieldAssociation' "
               "command='SetFieldAssociation' number_of_elements='1' default_values='0' "
               "panel_visibility='never'>\n"
            << "            </IntVectorProperty>\n\n";

        // Use single-value Properties widgets. The Python steering helper writes tuple zero
        // on vtkSteeringDataGenerator when a fixed property changes.
        if (!scalarLabels.empty()) {
            for (const auto& ch : channels_m) {
                const auto& control = scalarLabels.at(ch.label);
                const bool integer  = ch.isInteger || ch.isBool || ch.isButton;
                const char* type    = integer ? "IntVectorProperty" : "DoubleVectorProperty";
                sources_m << "      <" << type << " name='" << escapeXml(ch.label) << "' label='"
                          << escapeXml(control.label) << "' number_of_elements='1' default_values='"
                          << ch.defaultValue << "'>";
                if (!control.documentation.empty())
                    sources_m << "<Documentation>" << escapeXml(control.documentation)
                              << "</Documentation>";
                if (ch.isBool || ch.isButton)
                    sources_m << "<BooleanDomain name='bool'/>";
                sources_m << "</" << type << ">\n";
            }
            // Send authoritative simulation values back to the Live properties on the next
            // callback.
            sources_m
                << "      <Hints><IPPLFixedScalarControls/><CatalystInitializePropertiesWithMesh "
                   "mesh='steerable_channel_0D_mesh'>\n";
            for (const auto& ch : channels_m) {
                sources_m << "        <Property name='" << escapeXml(ch.label)
                          << "' association='point' array='steerable_field_f_"
                          << escapeXml(ch.label) << "'/>\n";
            }
            sources_m
                << "      </CatalystInitializePropertiesWithMesh></Hints>\n    </SourceProxy>\n";
            return;
        }
        // Add properties per non-array channel
        for (const auto& ch : channels_m) {
            if (ch.isArray)
                continue;
            const std::string& L = ch.label;
            const std::string& P = ch.propertyName.empty() ? ch.label : ch.propertyName;
            if (ch.isBool) {
                sources_m
                    << "            <IntVectorProperty name='" << P << "' label='" << P << "'\n"
                    << "                                  command='SetTuple1Int'\n"
                    << "                                  clean_command='Clear'\n"
                    << "                                  use_index='1'\n"
                    << "                                  initial_string='steerable_field_b_" << L
                    << "'\n"
                    //  << "                                  number_of_elements='1'\n"
                    << "                                  default_values='"
                    << (ch.defaultValue != 0.0 ? 1 : 0) << "'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  panel_widget='CheckBox'>\n"
                    << "              <BooleanDomain name='bool'/>\n"
                    << "            </IntVectorProperty>\n\n";
            } else if (ch.isButton) {
                sources_m
                    << "            <IntVectorProperty name='" << P << "' label='" << P << " '\n"
                    << "                                  command='SetTuple1Int'\n"
                    << "                                  clean_command='Clear'\n"
                    << "                                  use_index='1'\n"
                    //  << "                                  number_of_elements='1'\n"
                    << "                                  initial_string='steerable_field_b_" << L
                    << "'\n"
                    << "                                  default_values='0'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  immediate_apply='1'\n"
                    << "                                  panel_widget='CheckBox'>\n"
                    << "              <BooleanDomain name='bool'/>\n"
                    << "              <Documentation>\n"
                    << "              </Documentation>\n"
                    << "            </IntVectorProperty>\n\n";
            } else if (ch.isEnum) {
                sources_m
                    << "            <IntVectorProperty name='" << P << "'\n"
                    << "                                  command='SetTuple1Int'\n"
                    << "                                  clean_command='Clear'\n"
                    << "                                  use_index='1'\n"
                    << "                                  initial_string='steerable_field_b_" << L
                    << "'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  \n"
                    //  << "                                  number_of_elements='1'\n"
                    << "                                  default_values='" << ch.defaultInt
                    << "'\n"
                    << "                                  immediate_apply='1'\n"
                    << "                                  \n"
                    << "                                  >\n"
                    << "            </IntVectorProperty>\n\n";
            } else if (!ch.isVector) {
                const double sdef = ch.defaultValue;
                if (ch.isInteger) {
                    sources_m
                        << "            <IntVectorProperty name='" << P << "' label='" << P << "'\n"
                        << "                                  command='SetTuple1Int'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  use_index='1'\n"
                        //  << "                                  number_of_elements='1'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='"
                        << static_cast<int>(sdef) << "'\n"
                        << "                                  number_of_elements_per_command='1'\n"
                        << "                                  repeat_command='1'\n"
                        << "                                  >\n"
                        << "            </IntVectorProperty>\n\n";
                } else {
                    sources_m
                        << "            <DoubleVectorProperty name='" << P << "' label='" << P
                        << "'\n"
                        << "                                  command='SetTuple1Double'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  use_index='1'\n"
                        //  << "                                  number_of_elements='1'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='" << sdef << "'\n"
                        << "                                  number_of_elements_per_command='1'\n"
                        << "                                  repeat_command='1'\n"
                        << "                                  panel_widget='DoubleRange'\n"
                        << "                                  >\n"
                        << "            </DoubleVectorProperty>\n\n";
                }
            } else {
                const double d0 = ch.hasVectorRanges ? ch.vecDefaults[0] : ch.defaultValue;
                const double d1 = ch.hasVectorRanges ? ch.vecDefaults[1] : ch.defaultValue;
                const double d2 = ch.hasVectorRanges ? ch.vecDefaults[2] : ch.defaultValue;
                unsigned dim    = ch.vecDim;
                std::string cmd;
                if (ch.isInteger)
                    cmd = (dim == 1 ? "SetTuple1Int" : dim == 2 ? "SetTuple2Int" : "SetTuple3Int");
                else
                    cmd = (dim == 1   ? "SetTuple1Double"
                           : dim == 2 ? "SetTuple2Double"
                                      : "SetTuple3Double");
                std::string def;
                if (ch.isInteger) {
                    // format integer defaults without decimals
                    int i0 = static_cast<int>(d0);
                    int i1 = static_cast<int>(d1);
                    int i2 = static_cast<int>(d2);
                    def    = (dim == 1   ? std::to_string(i0)
                              : dim == 2 ? (std::to_string(i0) + " " + std::to_string(i1))
                                         : (std::to_string(i0) + " " + std::to_string(i1) + " "
                                         + std::to_string(i2)));
                } else {
                    def = (dim == 1   ? std::to_string(d0)
                           : dim == 2 ? (std::to_string(d0) + " " + std::to_string(d1))
                                      : (std::to_string(d0) + " " + std::to_string(d1) + " "
                                         + std::to_string(d2)));
                }
                if (ch.isInteger) {
                    sources_m
                        << "            <IntVectorProperty name='" << P << "' label='" << P << "'\n"
                        << "                                  command='" << cmd << "'\n"
                        << "                                  use_index='1'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='" << def << "'\n"
                        << "                                  number_of_elements='" << dim << "'\n"
                        << "                                  number_of_elements_per_command='"
                        << dim << "'\n"
                        << "                                  repeat_command='1'>\n"
                        << "            </IntVectorProperty>\n\n";
                } else {
                    sources_m
                        << "            <DoubleVectorProperty name='" << P << "' label='" << P
                        << "'\n"
                        << "                                  command='" << cmd << "'\n"
                        << "                                  use_index='1'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='" << def << "'\n"
                        << "                                  number_of_elements='" << dim << "'\n"
                        << "                                  number_of_elements_per_command='"
                        << dim << "'\n"
                        << "                                  repeat_command='1'>\n"
                        << "            </DoubleVectorProperty>\n\n";
                }
            }
        }

        // Property groups
        // Property groups per struct namespace (for singles) and a fallback 'Numerics' for loose
        // values Collect struct members (non-array) including numerics, bools, enums, and buttons
        std::map<std::string, std::vector<const Channel*>> structMembers;
        bool hasLooseNumerics = false;
        for (const auto& ch : channels_m) {
            if (ch.isArray)
                continue;
            // include bool, enum, button and numerics in struct groups
            if (ch.propertyName.find('.') != std::string::npos) {
                structMembers[ch.ns].push_back(&ch);
            } else {
                hasLooseNumerics = true;
            }
        }
        for (const auto& kv : structMembers) {
            const std::string& ns = kv.first;
            sources_m << "            <PropertyGroup label='" << ns
                      << "' panel_widget='PropertyCollection'>\n";
            sources_m << "                <Hints>\n";
            sources_m << "                  <PropertyCollectionWidgetPrototype group='misc' name='"
                      << ns << "Prototype' />\n";
            sources_m << "                </Hints>\n";
            for (const Channel* c : kv.second) {
                const std::string member = c->propertyName.substr(c->propertyName.find('.') + 1);
                const std::string P      = c->propertyName;
                sources_m << "                <Property name='" << P << "' function='" << ns << ":"
                          << member << "' label='" << P << "'/>\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }
        if (hasLooseNumerics) {
            sources_m << "            <PropertyGroup label='Numerics' "
                         "panel_widget='PropertyCollection'>\n";
            sources_m << "                <Hints>\n";
            sources_m << "                  <PropertyCollectionWidgetPrototype group='misc' "
                         "name='SteerableNumericsPrototype' />\n";
            sources_m << "                </Hints>\n";
            for (const auto& ch : channels_m) {
                if (ch.isArray || ch.isBool || ch.isButton || ch.isEnum)
                    continue;
                if (ch.propertyName.find('.') != std::string::npos)
                    continue;  // already grouped by struct
                if (ch.isVector) {
                    sources_m << "                <Property name='" << ch.propertyName
                              << "' function='vec" << ch.vecDim << "_" << ch.label << "' label='"
                              << ch.propertyName << "'/>\n";
                } else {
                    sources_m << "                <Property name='" << ch.propertyName
                              << "' function='scaleFactor_" << ch.label << "' label='"
                              << ch.propertyName << "'/>\n";
                }
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        bool hasEnums = false;
        for (const auto& ch : channels_m) {
            if (!ch.isArray && ch.propertyName.find('.') == std::string::npos && ch.isEnum
                && !ch.enumEntries.empty()) {
                hasEnums = true;
                break;
            }
        }
        if (hasEnums) {
            sources_m
                << "            <PropertyGroup label='Enums' panel_widget='PropertyCollection'>\n";
            sources_m << "                <Hints>\n";
            sources_m << "                  <PropertyCollectionWidgetPrototype group='misc' "
                         "name='SteerableEnumsPrototype' />\n";
            sources_m << "                </Hints>\n";
            for (const auto& ch : channels_m) {
                if (ch.isArray || ch.propertyName.find('.') != std::string::npos || !ch.isEnum
                    || ch.enumEntries.empty())
                    continue;
                sources_m << "                <Property name='" << ch.label
                          << "' function='PrototypeEnum_" << ch.label << "' label='" << ch.label
                          << "'/>\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        bool hasSwitches = false;
        for (const auto& ch : channels_m) {
            if (!ch.isArray && ch.propertyName.find('.') == std::string::npos && ch.isBool) {
                hasSwitches = true;
                break;
            }
        }
        if (hasSwitches) {
            sources_m << "            <PropertyGroup label='Switches'>\n";
            for (const auto& ch : channels_m) {
                if (ch.isArray || ch.propertyName.find('.') != std::string::npos || !ch.isBool)
                    continue;
                sources_m << "                <Property name='" << ch.label
                          << "' function='bool' label='" << ch.label << "' />\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        bool hasButtons = false;
        for (const auto& ch : channels_m) {
            if (!ch.isArray && ch.propertyName.find('.') == std::string::npos && ch.isButton) {
                hasButtons = true;
                break;
            }
        }
        if (hasButtons) {
            sources_m << "            <PropertyGroup label='Buttons / Triggers'>\n";
            for (const auto& ch : channels_m) {
                if (ch.isArray || ch.propertyName.find('.') != std::string::npos || !ch.isButton)
                    continue;
                sources_m << "                <Property name='" << ch.label << "' />\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        sources_m << "            <Hints>\n";
        sources_m << "              <CatalystInitializePropertiesWithMesh "
                     "mesh='steerable_channel_0D_mesh'>\n";
        for (const auto& ch : channels_m) {
            if (ch.isArray)
                continue;
            if (ch.isButton)
                continue;
            sources_m << "                <Property name='" << ch.propertyName
                      << "' association='point' array='steerable_field_f_" << ch.label << "' />\n";
        }
        sources_m << "              </CatalystInitializePropertiesWithMesh>\n";
        sources_m << "            </Hints>\n";

        sources_m << "        </SourceProxy>\n\n";
    }

    void ProxyWriter::appendArraySourceProxy(const std::string& ns,
                                             const std::vector<const Channel*>& chans) {
        // Per-array source proxy
        sources_m
            << "        <SourceProxy class='vtkSteeringDataGenerator' name='SteerableParameters_"
            << ns << "'>\n"
            << "            <IntVectorProperty name='PartitionType' command='SetPartitionType' "
               "number_of_elements='1' default_values='1' panel_visibility='never'>\n"
            << "            </IntVectorProperty>\n\n"
            << "            <IntVectorProperty name='FieldAssociation' "
               "command='SetFieldAssociation' number_of_elements='1' default_values='0' "
               "panel_visibility='never'>\n"
            << "            </IntVectorProperty>\n\n";

        // Determine initial list length for this namespace (0 means no list prepopulation)
        unsigned initLen = 0;
        auto itLen       = arrayInitialSize_m.find(ns);
        if (itLen != arrayInitialSize_m.end())
            initLen = itLen->second;

        for (const Channel* c : chans) {
            const std::string& P = c->propertyName;  // name without 'array:'
            const std::string& L = c->label;         // full label with 'array:' prefix
            if (c->isButton) {
                // Array buttons should be DoubleVectorProperty with checkbox UI; also pre-size
                // default_values
                sources_m << "            <IntVectorProperty name='" << P << "' label='" << P
                          << "'\n"
                          << "                                  command='SetTuple1Int'\n"
                          << "                                  clean_command='Clear'\n"
                          << "                                  use_index='1'\n"
                          << "                                  initial_string='steerable_field_b_"
                          << L << "'\n"
                          << "                                  default_values='";
                if (initLen > 0) {
                    for (unsigned i = 0; i < initLen; ++i) {
                        sources_m << 0;
                        if (i + 1 < initLen)
                            sources_m << " ";
                    }
                } else {
                    sources_m << 0;
                }
                sources_m
                    << "'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  panel_widget='CheckBox'\n"
                    << "                                  >\n"
                    << "            </IntVectorProperty>\n\n";
            } else if (c->isBool) {
                sources_m << "            <IntVectorProperty name='" << P << "' label='" << P
                          << "'\n"
                          << "                                  command='SetTuple1Int'\n"
                          << "                                  clean_command='Clear'\n"
                          << "                                  use_index='1'\n"
                          << "                                  initial_string='steerable_field_b_"
                          << L << "'\n"
                          << "                                  default_values='";
                if (initLen > 0) {
                    int v = (c->defaultValue != 0.0 ? 1 : 0);
                    for (unsigned i = 0; i < initLen; ++i) {
                        sources_m << v;
                        if (i + 1 < initLen)
                            sources_m << " ";
                    }
                } else {
                    sources_m << (c->defaultValue != 0.0 ? 1 : 0);
                }
                sources_m
                    << "'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  >\n"
                    << "            </IntVectorProperty>\n\n";
            } else if (c->isEnum) {
                sources_m
                    << "            <IntVectorProperty name='" << P << "'\n"
                    << "                                  command='SetTuple1Int'\n"
                    << "                                  clean_command='Clear'\n"
                    << "                                  use_index='1'\n"
                    << "                                  initial_string='steerable_field_b_" << L
                    << "'\n"
                    << "                                  number_of_elements_per_command='1'\n"
                    << "                                  repeat_command='1'\n"
                    << "                                  default_values='";
                if (initLen > 0) {
                    for (unsigned i = 0; i < initLen; ++i) {
                        sources_m << c->defaultInt;
                        if (i + 1 < initLen)
                            sources_m << " ";
                    }
                } else {
                    sources_m << c->defaultInt;
                }
                sources_m << "'\n"
                          << "                                  immediate_apply='1'>\n"
                          << "            </IntVectorProperty>\n\n";
            } else if (c->isVector) {
                const double d0 = c->hasVectorRanges ? c->vecDefaults[0] : c->defaultValue;
                const double d1 = c->hasVectorRanges ? c->vecDefaults[1] : c->defaultValue;
                const double d2 = c->hasVectorRanges ? c->vecDefaults[2] : c->defaultValue;
                unsigned dim    = c->vecDim;
                std::string cmd;
                if (c->isInteger)
                    cmd = (dim == 1 ? "SetTuple1Int" : dim == 2 ? "SetTuple2Int" : "SetTuple3Int");
                else
                    cmd = (dim == 1   ? "SetTuple1Double"
                           : dim == 2 ? "SetTuple2Double"
                                      : "SetTuple3Double");
                auto writeDef = [&](unsigned count) {
                    for (unsigned i = 0; i < count; ++i) {
                        if (dim == 1)
                            sources_m << d0;
                        else if (dim == 2)
                            sources_m << d0 << " " << d1;
                        else
                            sources_m << d0 << " " << d1 << " " << d2;
                        if (i + 1 < count)
                            sources_m << " ";
                    }
                };
                if (c->isInteger) {
                    sources_m
                        << "            <IntVectorProperty name='" << P << "' label='" << P << "'\n"
                        << "                                  command='" << cmd << "'\n"
                        << "                                  use_index='1'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='";
                } else {
                    sources_m
                        << "            <DoubleVectorProperty name='" << P << "' label='" << P
                        << "'\n"
                        << "                                  command='" << cmd << "'\n"
                        << "                                  use_index='1'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='";
                }
                if (initLen > 0) {
                    writeDef(initLen);
                } else {
                    writeDef(1);
                }
                sources_m << "'\n"
                          << "                                  number_of_elements_per_command='"
                          << dim << "'\n"
                          << "                                  repeat_command='1'>\n";
                if (c->isInteger) {
                    sources_m << "            </IntVectorProperty>\n\n";
                } else {
                    sources_m << "            </DoubleVectorProperty>\n\n";
                }
            } else {
                const double sdef = c->defaultValue;
                if (c->isInteger) {
                    sources_m
                        << "            <IntVectorProperty name='" << P << "' label='" << P << "'\n"
                        << "                                  command='SetTuple1Int'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  use_index='1'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='";
                    if (initLen > 0) {
                        for (unsigned i = 0; i < initLen; ++i) {
                            sources_m << static_cast<int>(sdef);
                            if (i + 1 < initLen)
                                sources_m << " ";
                        }
                    } else {
                        sources_m << static_cast<int>(sdef);
                    }
                    sources_m
                        << "'\n"
                        << "                                  number_of_elements_per_command='1'\n"
                        << "                                  repeat_command='1'\n"
                        << "                                  >\n"
                        << "            </IntVectorProperty>\n\n";
                } else {
                    sources_m
                        << "            <DoubleVectorProperty name='" << P << "' label='" << P
                        << "'\n"
                        << "                                  command='SetTuple1Double'\n"
                        << "                                  clean_command='Clear'\n"
                        << "                                  use_index='1'\n"
                        << "                                  initial_string='steerable_field_b_"
                        << L << "'\n"
                        << "                                  default_values='";
                    if (initLen > 0) {
                        for (unsigned i = 0; i < initLen; ++i) {
                            sources_m << sdef;
                            if (i + 1 < initLen)
                                sources_m << " ";
                        }
                    } else {
                        sources_m << sdef;
                    }
                    sources_m
                        << "'\n"
                        << "                                  number_of_elements_per_command='1'\n"
                        << "                                  repeat_command='1'\n"
                        << "                                  >\n"
                        << "            </DoubleVectorProperty>\n\n";
                }
            }
        }

        // Optional property group via per-struct prototype when members have 'ns.member'
        bool hasStructMembers = false;
        for (const Channel* c : chans) {
            if (c->propertyName.find('.') != std::string::npos) {
                hasStructMembers = true;
                break;
            }
        }
        if (hasStructMembers) {
            sources_m << "            <PropertyGroup label='" << ns
                      << "' panel_widget='PropertyCollection'>\n";
            sources_m << "                <Hints>\n";
            sources_m << "                  <PropertyCollectionWidgetPrototype group='misc' name='"
                      << ns << "Prototype' />\n";
            sources_m << "                </Hints>\n";
            for (const Channel* c : chans) {
                if (c->propertyName.find('.') == std::string::npos)
                    continue;
                std::string member = c->propertyName.substr(c->propertyName.find('.') + 1);
                sources_m << "                <Property name='" << c->propertyName << "' function='"
                          << ns << ":" << member << "' label='" << c->propertyName << "'/>\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        // Property group for basic-type array channels (no struct member part)
        // Reference the per-ns prototype '<ns>Prototype' and map property by same name.
        bool hasBasicArray = false;
        for (const Channel* c : chans) {
            if (c->propertyName.find('.') == std::string::npos) {
                hasBasicArray = true;
                break;
            }
        }
        if (hasBasicArray) {
            sources_m << "            <PropertyGroup label='" << ns
                      << "' panel_widget='PropertyCollection'>\n";
            sources_m << "                <Hints>\n";
            sources_m << "                  <PropertyCollectionWidgetPrototype group='misc' name='"
                      << ns << "Prototype' />\n";
            sources_m << "                </Hints>\n";
            for (const Channel* c : chans) {
                if (c->propertyName.find('.') != std::string::npos)
                    continue;
                const std::string& P = c->propertyName;
                sources_m << "                <Property name='" << P << "' function='" << ns
                          << "' label='" << P << "'/>\n";
            }
            sources_m << "            </PropertyGroup>\n\n";
        }

        // Hints mapping to per-array mesh
        sources_m << "            <Hints>\n";
        sources_m << "              <CatalystInitializePropertiesWithMesh "
                     "mesh='steerable_channel_1D_mesh_array:"
                  << ns << "'>\n";
        for (const Channel* c : chans) {
            sources_m << "                <Property name='" << c->propertyName
                      << "' association='point' array='steerable_field_f_" << c->label << "' />\n";
        }
        sources_m << "              </CatalystInitializePropertiesWithMesh>\n";
        sources_m << "            </Hints>\n";

        sources_m << "        </SourceProxy>\n\n";
    }

    // ------------------------------ Config management --------------------------------

    void ProxyWriter::applyScalarConfig(Channel& ch) const {
        auto it = labelScalarCfg_m.find(ch.label);
        if (it != labelScalarCfg_m.end() && it->second.has) {
            ch.hasScalarRange   = true;
            ch.scalarMin        = it->second.min;
            ch.scalarMax        = it->second.max;
            ch.defaultValue     = it->second.def;
            ch.hasScalarDefault = true;
        }
    }

    bool ProxyWriter::loadConfigFromYamlFile(const std::string& path) {
        try {
            conduit_cpp::Node root;
            conduit_node_load(conduit_cpp::c_node(&root), path.c_str(), "yaml");
            return loadConfigFromConduitNode(root);
        } catch (const std::exception& error) {
            labelScalarCfg_m.clear();
            labelVectorCfg_m.clear();
            hasConfig_m = false;
            std::cerr << "Warning: Unable to parse Catalyst steering config '" << path
                      << "': " << error.what() << '\n';
            return false;
        }
    }

    bool ProxyWriter::loadConfigFromYamlString(const std::string& yaml) {
        try {
            conduit_cpp::Node root;
            conduit_node_parse(conduit_cpp::c_node(&root), yaml.c_str(), "yaml");
            return loadConfigFromConduitNode(root);
        } catch (const std::exception& error) {
            labelScalarCfg_m.clear();
            labelVectorCfg_m.clear();
            hasConfig_m = false;
            std::cerr << "Warning: Unable to parse Catalyst steering YAML: " << error.what()
                      << '\n';
            return false;
        }
    }

    bool ProxyWriter::loadConfigFromConduitNode(const conduit_cpp::Node& root) {
        std::map<std::string, ScalarCfg> scalarConfigs;
        std::map<std::string, VectorCfg> vectorConfigs;

        if (!root.has_path("ranges")) {
            labelScalarCfg_m.clear();
            labelVectorCfg_m.clear();
            hasConfig_m = false;
            return false;
        }

        const auto ranges = root["ranges"];
        if (!ranges.dtype().is_object()) {
            throw std::runtime_error("The 'ranges' entry must be a YAML mapping");
        }

        for (conduit_index_t i = 0; i < ranges.number_of_children(); ++i) {
            const auto range = ranges.child(i);
            if (!range.dtype().is_object()) {
                throw std::runtime_error("Range '" + range.name() + "' must be a YAML mapping");
            }

            ScalarCfg scalar;
            VectorCfg vector;
            vector.uniform = true;

            const auto readOptionalNumber = [&range](const std::string& key, double& value) {
                if (!range.has_child(key))
                    return false;

                const auto node = range[key];
                if (!node.dtype().is_number() || node.number_of_elements() != 1) {
                    throw std::runtime_error("Range value '" + range.name() + "/" + key
                                             + "' must be a numeric scalar");
                }
                value = node.to_double();
                return true;
            };

            const bool hasMin     = readOptionalNumber("min", scalar.min);
            const bool hasMax     = readOptionalNumber("max", scalar.max);
            const bool hasDefault = readOptionalNumber("default", scalar.def);
            scalar.has            = hasMin || hasMax || hasDefault;
            if (!scalar.has)
                continue;

            vector.has  = true;
            vector.umin = scalar.min;
            vector.umax = scalar.max;
            vector.udef = scalar.def;
            scalarConfigs.emplace(range.name(), scalar);
            vectorConfigs.emplace(range.name(), vector);
        }

        labelScalarCfg_m = std::move(scalarConfigs);
        labelVectorCfg_m = std::move(vectorConfigs);
        hasConfig_m      = !labelScalarCfg_m.empty();
        return hasConfig_m;
    }

}  // namespace ippl
