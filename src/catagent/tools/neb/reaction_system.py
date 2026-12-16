from nebkit import ReactionSystem
from typing import Dict, List, Tuple, Literal, Any
from ase.io import read, write 
from ase import Atoms 
import os, pickle, json
from langchain.tools import tool, ToolRuntime


class ReactionSystemToolSets:
    def __init__(self):
        self.reactions_systems:Dict[str, Dict[str, ReactionSystem]] = dict() 

    def create(self):
        this = self

        @tool 
        def dump(runtime:ToolRuntime[Any],
                 system_name: str, 
                 file_path:str):
            '''
            Dump a reaction system object to a pkl file.
            Args:
                system_name: Name of the reaction system.
                file_path: Absolute path to a pkl file.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ]
            
            if (not thread_id in this.reactions_systems) or \
                (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            with open(file_path, mode="wb") as f:
                obj = this.reactions_systems[thread_id][system_name]
                pickle.dump(obj, f)
            return f"Reaction system {system_name} is dumped to {file_path}."

        @tool 
        def load_from_file(system_name: str, file_path:str, runtime:ToolRuntime[Any]):
            '''
            Load a reaction system object from the pickle file and assign a name to it.
            Args:
                system_name: Name of the reaction system.
                file_path: Absolute path to the pickle file which contains a reaction system object.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            with open(file_path, mode="rb") as f:
                obj = pickle.load(f)
                if not thread_id in this.reactions_systems:
                    this.reactions_systems[thread_id] = dict()
                this.reactions_systems[thread_id][system_name] = obj 
            return f"ReactionSystem object is loaded from {file_path}, with key {system_name}." 

        @tool
        def has_reaction_system(system_name: str, runtime:ToolRuntime[Any])->bool:
            '''
            Cheack if a reaction system exist.
            Args:
                system_name: Name of the reaction system.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ]
            if not thread_id in this.reactions_systems:
                return False 
            if not system_name in this.reactions_systems[thread_id]:
                return False 
            return True

        @tool
        def delete_reaction_system(system_name: str, runtime:ToolRuntime[Any]) -> str:
            '''
            Delete a reaction system.
            Args:
                system_name: Name of the reaction system.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            if not thread_id in this.reactions_systems:
                return "No reaction system exists in the current thread."
            if not system_name in this.reactions_systems[thread_id]:
                return f"{system_name} does not exist in current thread."
            this.reactions_systems[thread_id].pop(system_name)
            return f"{system_name} is deleted from current thread."


        @tool 
        def create_reaction_system(
            runtime:ToolRuntime[Any],
            system_name: str,
            reactants_mol_pathes:List[str],
            products_mol_pathes:List[str],
            json_log_path: str,
            visualization_dir: str):
            '''
            Create a `ReactionSystem` object. A molecule should only appear one time. For example, for reaction "N2 + 3*H2 <-> 2*NH3", just call this tool by `reactants_mol_pathes=['/path/to/N2.xyz', '/path/to/H2.xyz']` and `products_mol_pathes = ['/path/to/NH3.xyz']`. 
            Args:
                system_name: A short name of the reaction system, e.g. 'CO2,CH4->CO,H2,H2O'.
                reactants_mol_pathes: Path to reactant molecules files (usually in `.xyz` format).
                products_mol_pathes: Path to product molecules files.
                json_log_path: Path to the json file which logs the state of `ReactionSystem` object.
                visualization_dir: The dir path to save visualization pictures of intermediate species and reactions.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            if thread_id in this.reactions_systems and system_name in this.reactions_systems[thread_id]:
                raise RuntimeError(f"Reaction system {system_name} already exists.")

            reactants = []
            for item in reactants_mol_pathes:
                if not os.path.isfile(item):
                    raise FileNotFoundError(f"Error: {item} is not a file.")
                try:
                    reactants.append(read(item))
                except Exception as e:
                    raise RuntimeError(f"Error: {item} can not be read by ase. {e}")
            
            products = []
            for item in products_mol_pathes:
                if not os.path.isfile(item):
                    raise FileNotFoundError(f"Error: {item} is not a file. ")
                try:
                    products.append(read(item))
                except Exception as e:
                    raise RuntimeError(f"Error: {item} can not be read by ase. {e}")

            if not thread_id in this.reactions_systems:
                this.reactions_systems[thread_id] = dict()

            rs = ReactionSystem(reactants, products)
            rs.json_log_path = json_log_path
            rs.visualization_dir = visualization_dir

            this.reactions_systems[thread_id][system_name] = rs 
            msg = f"Reaction system {system_name} is created. To generate reactions, call `generate_elementary_steps`."           
            return msg

        @tool 
        def render(runtime:ToolRuntime[Any], system_name: str, backend:Literal["ase", "rdkit"] = "rdkit"):
            '''
            Render the intermediates and reactions to pictures.
            Args:
                system_name: Name of the reaction system.
                backend: The backend used to render the reaction system.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            if (not thread_id in this.reactions_systems) or \
                    (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            rs = this.reactions_systems[thread_id][system_name]

            if not os.path.isdir(rs.visualization_dir):
                os.makedirs(rs.visualization_dir, exist_ok=True)

            result = os.listdir(rs.visualization_dir)
            for f in result:
                os.remove(os.path.join(rs.visualization_dir, f))

            msg = rs.render_system(rs.visualization_dir, backend=backend)
            return msg

        @tool 
        def generate_elementary_steps(
            runtime:ToolRuntime[Any], 
            system_name: str,
            ntimes:int = -1,
            max_natoms_tot:int = -1, 
            min_natoms_tot:int = 0, 
            max_natoms:Dict[str, int] = None, 
            min_natoms:Dict[str, int] = None, 
            forbidden_pattern: List[Tuple[str, str]] = None):
            '''
            NOTE: You should firstly call `pause_to_ask` to ask the user to specify the args of this tool.

            Generate intermediate species and ONE bond forming or breaking elementary steps satisfying certain constraints. For composite reactions such as (1) Boudouard: CO + CO <-> C + CO2 and (2) Protonation dehydration reaction: NH2OH + H <-> NH2 + H2O, call `merge_reactions` to merge related reactions to generate them.

            Be careful to set the constraints, or no reactions will be generated. For example, if you set `min_natoms_tot=2` for reaction "CH4+CO2<->2 H2 + 2*CO", then nothing can be generated, all reactions are forbidden because molecules cannot dissociate (violating `min_natoms_tot=2` constraint).
            
            Generate two files: a json file containing the information of reaction system and a `intermediates.extxyz` file containing all the species. The json file has 3 fields:
            - n_reactions: The number of reactions.
            - n_species: The number of intermediate species.
            - reactions: A dict list, contains information of each reaction.
                - id: Id of reaction.
                - reac_str: The string representation of reaction.
                - reactant_indices: The indices of reactants in `intermediates.extxyz`
                - product_indices: The indices of products.

            Args:
                system_name: Name of the reaction system, the corresponding `ReactionSystem` object should be created in advance.
                ntimes: `ntimes = -1` (default) use BFS to find all possible elementary steps. `ntimes > 0` sample the elementary steps n times using DFS (usually fail).
                max_natoms_tot: Max number of atoms in the intermediates. `-1` means no limitation.
                min_natoms_tot: Min number of atoms in the intermediates.
                max_natoms: A `dict` used to limit the max number of atoms of each element in the intermediates. If omitted, a default value is calculated from the final products.
                min_natoms: A `dict` used to limit the min number of atoms of each element in the intermediates.
                forbidden_pattern: A list of forbidden substructures represented by molecular graph, e.g., `('H,O,C,O,H','0-1,1-2,2-3,3-4')` represents geminal diol; `('C,O,O', '0-1,1-2')` represents a "C-O-O" sub-structure. If omitted, a list of default patterns are generated.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            if (not thread_id in this.reactions_systems) or \
                  (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            rs = this.reactions_systems[thread_id][system_name]
            flag, msg = rs.generate_elementary_steps(ntimes=ntimes,
                                         max_natoms_tot=max_natoms_tot,
                                         min_natoms_tot=min_natoms_tot,
                                         max_natoms=max_natoms,
                                         min_natoms=min_natoms,
                                         forbidden_pattern=forbidden_pattern)
            if not flag:
                return msg
            msg_dump = rs.dump_info(rs.json_log_path)
            return f"{msg}\n{msg_dump}\nCall `render` to visualize the reactions."


        @tool
        def delete_species(runtime:ToolRuntime[Any],
                           system_name: str, 
                           species_indices: List[int] = []):
            '''
            NOTE: You should firstly call `pause_to_ask`  to ask user for the species indices they want to delete.

            Delete intermediate speices from the system. Related or isolated reactions will also be deleted. Reactions and species indices will change after deletion. If you want to call this tool again, please tell the user new indices. Json log file and intermediates.extxyz will be updated.
            Args:
                system_name: Name of the reaction system.
                species_indices: Indices of intermediate speices.
            '''
            if not species_indices:
                return "No species indices indices are set, no intermediate speices are deleted."
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ]
            if (not thread_id in this.reactions_systems) or \
                    (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            rs = this.reactions_systems[thread_id][system_name]
            rs.delete_species(species_indices)
            msg = rs.dump_info(rs.json_log_path)
            return f"Intermediates {species_indices} are deleted. {msg}"

        @tool
        def delete_reactions(runtime:ToolRuntime[Any],
                             system_name: str, 
                             reaction_indices: List[int] = []):
            '''
            NOTE: You should firstly call `pause_to_ask`  to ask user for the reaction indices they want to delete.

            Delete reactions from the system. If reactions which are not in `reaction_indices` become isolated, they will be automatically deleted, related intermediate species will also be deleted. Reactions and species indices will change after deletion. If you want to call this tool again, please tell the user new indices. Json log file and intermediates.extxyz will be updated.
            Args:
                system_name: Name of the reaction system.
                reaction_indices: Indices of reactions. 
            '''
            if not reaction_indices:
                return "No reaction indices are set, no reactions are deleted."
            
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ] 
            if (not thread_id in this.reactions_systems) or \
                    (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            rs = this.reactions_systems[thread_id][system_name]
            index = sorted(reaction_indices, reverse=True)
            rs.delete_reactions(index)
            msg = rs.dump_info(rs.json_log_path)
            return f"Reactions {reaction_indices} are deleted. {msg}"

        @tool 
        def merge_reactions(runtime:ToolRuntime[Any],
                            system_name: str, 
                            reaction_index_pairs: List[Tuple[int, int]]):
            '''
            NOTE: You should firstly call `pause_to_ask`  to let the user set reaction indices pairs they want to merge.

            Merge reactions in the system. Json log file and intermediates.extxyz will be updated. This function is used to generated composite steps such as Boudouard and protonation dehydration reaction. 
            Args:
                system_name: Name of the reaction system.
                reaction_index_pairs: A list of tuples, each tuple contains the indices of reactions need to be merged. The second reaction in each tuple only allows one-bond change. For example, if you want to generate a carbene insertion reaction: CH2: + CH3CH2CH3 <-> CH3CH2CH2CH3, by merging single bond reactions (0) CH3CH2CH3 <-> CH3CH2 + CH3 (1) CH3CH2 + CH2 <-> CH3CH2CH2 (3) CH3CH2CH2 + CH3 <-> CH3CH2CH2CH3, you should firstly merge (0,1), this will generate a new reaction (x), then you merge (x, 2), x should be in the left.
            ''' 
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ]
            if (not thread_id in this.reactions_systems) or \
                    (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            rs = this.reactions_systems[thread_id][system_name]

            for a, b in reaction_index_pairs:
                rs.merge_reactions(a, b)
            
            msg = rs.dump_info(rs.json_log_path)
            return f"Reaction pairs {reaction_index_pairs} are merged. Call `delete_reactions` to delete redundant reactions. {msg}"

        @tool 
        def bind_to_surface(runtime:ToolRuntime[Any], 
                            system_name: str,
                            surface_structure_path:str,
                            sites_info_json: str,
                            sites_group_indices:List[int],
                            cwd:str = None,
                            exchange_sites:bool = False):
            '''
            NOTE: You should firstly call `pause_to_ask`  to let the user set the indices of sites groups `sites_group_indices` that will be used. After calling this tool, also call `pause_to_ask` to let the user select the configurations they want for each reaction.

            Build initial and final states (in POSCAR format) of elementary reactions on the given surface. Atomic indices are automatically matched, fragments are aligned. Structure files will be put in dirs `reaction_<reaction_index>` and will be named by `POSCAR_<state>_<conf_index>`. Here `<state>` is `ini` for `fin`, `<conf_index>` is the index of configuration.
            This tool also generate a json file `binding_info.json` with the following fields:
            - surface_structure: Path to surface structure.
            - n_reactions: The number of reactions
            - reactions_info: A list of dict, each dict has 2 fields:
                - reaction_string: String representation of a reaction.
                - ads_atom_indices: The atomic indices of adsorbate atoms.
            Only species that appear alone on one side of at least one reaction are included. Species that only appear together with another fragment (i.e. co-adsorbed species) are not included, these are usually single atom adsorbates such as C, H and O, you can build them by `build_adsorption_configs_on_surface` tool in "structure_building_tools" collection. 

            This tool firstly try to find two binding sites (in the same group or different groups), if there are two sites (i,j) satisfying `median_dist - 0.2 < d(i,j) < median_dist * 2`, then (i,j) can be used as binding sites of IS and FS. Here dist(i,j) is the distance between sites i and j; `median_dist` is the median distance between two surface atoms, for clean surface, this is just the distance of two nearest surface atoms, which is also the distance of second nearest hollow sites (consider a flat fcc(111) surface). For two sites A and B, combinations A-A, B-B and A-B will be considered, let `n = len(sites_group_indices)`, there will be at most `n*(n-1)/2` different configurations for each reaction. 

            Args:
                system_name: Name of the reaction system.
                surface_structure_path: Path to a surface structure file, should be readable to ase.
                sites_info_json: A json file (generated by tool `get_surface_sites` in "structure_building_tools" collection) with the following fields:
                    - "outmost_atoms_indices": A list containing the atomic indices of outmost atoms of the surface.
                    - "median_dist": The median of the distances among surface atoms.
                    - "sites": A list of dict. Each dict has two fields:
                        - "idx": a tuple, 3 atomic indices of surface atoms.
                        - "pos": The position of the site, average Cartesian coordinates of the 3 atoms.
                    - "groups": A list, each item is a list of int, representing a group of surface sites.
                sites_group_indices: A list of int, set the sites group indices will be used.
                cwd: Current working directory. 
                exchange_sites: If exchange the sites when bind IS and FS to surface. For asymmetric reaction, such as C+H<-> CH, if we bind IS on two sites A and B, there will be two cases: C-A, H-B and C-B, H-A. This  usually doesn't make much difference for the TS energy, to limit computation cost, recommend `False` for this option.
            '''
            stepnode_thread_id:str = runtime.config.get("configurable", {}).get("thread_id") 
            thread_id = stepnode_thread_id[0:stepnode_thread_id.find(':') ]
            if (not thread_id in this.reactions_systems) or \
                    (not system_name in this.reactions_systems[thread_id]):
                raise KeyError(f"{system_name} dose not exist. Check the system name or create it.")
            
            rs:ReactionSystem = this.reactions_systems[thread_id][system_name]

            old_wd = os.getcwd()
            if cwd:
                os.chdir(cwd)
            
            if not os.path.isfile(sites_info_json):
                raise FileNotFoundError(f"{sites_info_json} is not a file.")
            if not os.path.isfile(surface_structure_path):
                raise FileNotFoundError(f"{surface_structure_path} is not a file.")

            info = dict()
            info["surface_structure"] = surface_structure_path 
            surface_atoms = read(surface_structure_path)

            obj = None 
            with open(sites_info_json, mode="r") as f:
                obj = json.load(f)
                for key in ["outmost_atoms_indices", "median_dist", "sites", "groups"]:
                    if not key in obj:
                        raise KeyError(f"Key {key} does not exist in the json loaded from {sites_info_json}.")
                n_groups = len(obj["groups"])
                for idx in sites_group_indices:
                    if idx >= n_groups:
                        raise IndexError(f"There are {n_groups} groups sites, index {idx} is out of range.")
                
            result = rs.bind_to_surface(surface_atoms, obj, sites_group_indices, exchange_sites)
            reactions_result_list = result[1]
            
            info["n_reactions"] = len(reactions_result_list)
            reactions_info = []
            for j, reac in enumerate(reactions_result_list):
                os.makedirs(f"reaction_{j}", exist_ok=True)
                reactions_info.append({
                    "reaction_string": reac["name"],
                    "ads_atom_indices": reac["ads_atoms_index"]
                })
                ini_list:List[Atoms] = reac["ini"]
                fin_list:List[Atoms] = reac["fin"]
                for k in range(len(ini_list)):
                    write(f"reaction_{j}/POSCAR_ini_{k}", ini_list[k])
                    write(f"reaction_{j}/POSCAR_fin_{k}", fin_list[k])
            info["reactions_info"] = reactions_info
            with open(f"binding_info.json", mode="w") as f:
                json.dump(info, f, indent=4)
           
            if cwd:
                os.chdir(old_wd)

            return f"The POSCARs initial and final states are written to {cwd if cwd else old_wd}."

            
        return [dump, load_from_file, has_reaction_system, delete_reaction_system, 
                create_reaction_system, render, generate_elementary_steps, 
                delete_species, merge_reactions, delete_reactions, bind_to_surface]
    
