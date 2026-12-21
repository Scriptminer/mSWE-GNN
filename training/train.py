# Libraries
import copy
import fsspec
import os
import numpy as np
import pickle
import scipy.spatial
import time
import torch
import torch.optim as optim
import lightning as L
from lightning.pytorch.callbacks import Callback, BatchSizeFinder
from torch_geometric.loader import DataLoader
from torch_geometric.data.batch import Batch
import torch_geometric.data
import xarray as xr

from training.loss import loss_function
from utils.miscellaneous import get_rollout_loss, get_CSI
from utils.dataset import use_prediction, apply_boundary_condition, create_data_attr, to_temporal, get_temporal_samples_size
from utils.scaling import get_scalers

def adapt_batch_training(batch):
    """Corrects batch features for multiscale batches and so that there are also less if/else conditions later on"""
    assert isinstance(batch, Batch), "This function requires a torch_geometric.data.batch.Batch object as input"
    temp = batch.clone()
    temp.node_BC = torch.cat([temp.ptr[i]+temp[i].node_BC for i in range(temp.num_graphs)])
    temp.temporal_res = temp.temporal_res[0]
    temp.previous_t = temp.previous_t[0]
    if 'edge_ptr' in temp.keys():
        update_batch_multiscale(temp)    
        temp.node_BC_ptr = torch.tensor([torch.where(torch.logical_and(temp.node_ptr[:,0] <= node, node <= temp.node_ptr[:,-1]))[0] 
                                                                    for node in temp.node_BC.cpu()])
    else:
        temp.node_BC_ptr = torch.tensor([torch.where(torch.logical_and(temp.ptr[0] <= node, node <= temp.ptr[-1]))[0] 
                                                                    for node in temp.node_BC.cpu()])
    return temp

def update_batch_multiscale(batch):
    """Updates the batch for multiscale models, in particular corrects the partitionings needed in MSGNN"""
    batch_edge_ptr = batch.edge_ptr.reshape(batch.num_graphs, -1)
    batch_intra_edge_ptr = batch.intra_edge_ptr.reshape(batch.num_graphs, -1)
    batch_node_ptr = batch.node_ptr.reshape(batch.num_graphs, -1)
    num_scales = batch_intra_edge_ptr.shape[1]

    updated_batch_edge_ptr = [batch_edge_ptr[0]]
    updated_batch_intra_edge_ptr = [batch_intra_edge_ptr[0]]
    updated_batch_node_ptr = [batch_node_ptr[0]]

    for line in batch_edge_ptr[1:]:
        updated_batch_edge_ptr.append(line + updated_batch_edge_ptr[-1].max())
        
    for line in batch_intra_edge_ptr[1:]:
        updated_batch_intra_edge_ptr.append(line + updated_batch_intra_edge_ptr[-1].max())

    for line in batch_node_ptr[1:]:
        updated_batch_node_ptr.append(line + updated_batch_node_ptr[-1].max())

    updated_batch_edge_ptr = torch.stack(updated_batch_edge_ptr)
    updated_batch_intra_edge_ptr = torch.stack(updated_batch_intra_edge_ptr)
    updated_batch_node_ptr = torch.stack(updated_batch_node_ptr)

    intra_mesh_edge_index = [torch.cat([batch.intra_mesh_edge_index[:,j[0]:j[1]] for j in updated_batch_intra_edge_ptr[:,i:i+2]], 1) 
                             for i in range(num_scales-1)]
    edge_index = [torch.cat([batch.edge_index[:,j[0]:j[1]] for j in updated_batch_edge_ptr[:,i:i+2]], 1) for i in range(num_scales)]
    edge_attr = [torch.cat([batch.edge_attr[j[0]:j[1]] for j in updated_batch_edge_ptr[:,i:i+2]]) for i in range(num_scales)]

    batch.node_ptr = updated_batch_node_ptr
    batch.edge_index = torch.cat(edge_index, 1)
    batch.edge_attr = torch.cat(edge_attr)
    batch.edge_ptr = torch.LongTensor(np.cumsum([0] + [edge.shape[1] for edge in edge_index]))
    batch.intra_edge_ptr = torch.LongTensor(np.cumsum([0] + [edge.shape[1] for edge in intra_mesh_edge_index]))
    batch.intra_mesh_edge_index = torch.cat(intra_mesh_edge_index,1)

@torch.no_grad()
def rollout_test(model, batch, save_volume_diff=False):
    '''
    Function that tests a model and returns the rollout prediction
    ------
    model: nn.Model
        e.g., GNN model
    batch: torch_geometric.data.data.Batch
        single or multiple graphs stacked in a batched fashion
    '''
    if isinstance(batch, Batch):
        temp = adapt_batch_training(batch)
    else:
        temp = batch.clone()
        
    dynamic_vars = model.previous_t*model.NUM_WATER_VARS
    assert temp.x.shape[-1] >= dynamic_vars, "The number of dynamic variables is greater than the number of node features"
    final_step = batch.y.shape[-1]
    predicted_rollout = []
    volume_diff = torch.zeros((final_step, len(temp.node_BC)), dtype=temp.x.dtype, device=temp.x.device)

    for time_step in range(final_step):
        #print(f"temp.x[temp.node_BC] before: {temp.x[temp.node_BC]}")
        #print(f"temp.area.shape: {temp.area.shape}, BCarea: {temp.area[temp.node_BC]}")
        temp.x[:,-dynamic_vars:] = apply_boundary_condition(temp.x[:,-dynamic_vars:], 
                                                            temp.BC[:,:,time_step], 
                                                            temp.node_BC, type_BC=temp.type_BC,
                                                            volume_diff=volume_diff[time_step],
                                                            face_BC_area=temp.area[temp.node_BC],
                                                            temporal_res_seconds=10)
        #print(f"temp.x[temp.node_BC] after: {temp.x[temp.node_BC]}")
        #print(time_step, volume_diff)
        pred = model(temp)
        temp.x = use_prediction(temp.x, pred, model.previous_t)
        predicted_rollout.append(pred)

    if save_volume_diff:
        np.savez_compressed(f"predictions_volume_diff_{time.strftime('%Y-%m-%d-%H%M')}.npz", volume_diff=torch.Tensor.numpy(volume_diff, force=True))
    return torch.stack(predicted_rollout, -1)

class LightningTrainer(L.LightningModule):
    def __init__(self, model, lr_info, trainer_options, temporal_test_dataset_parameters):
        '''
        model: nn.Model
            e.g., GNN model
        lr_info: dict
            learning rate information
        trainer_options: dict
            trainer options
        temporal_test_dataset_parameters: dict
            temporal test dataset parameters
        '''
        super().__init__()
        self.model = model
        self.dynamic_vars = self.model.previous_t*self.model.NUM_WATER_VARS
        self.lr_info = lr_info
        self.learning_rate = lr_info['learning_rate']
        self.batch_size = trainer_options['batch_size']
        self.only_where_water = trainer_options['only_where_water']
        self.conservation = trainer_options['conservation']
        self.velocity_scaler = trainer_options['velocity_scaler']
        self.type_loss = trainer_options['type_loss']
        self.rollout_loss = trainer_options.get('rollout_loss', True)
        self.temporal_test_dataset_parameters = temporal_test_dataset_parameters
        self.rollout_steps = 1
        assert self.type_loss in ['RMSE','MAE'], "loss_type must be either 'RMSE' or 'MAE'"        
        self.curriculum_epoch = trainer_options['curriculum_epoch']
        self.save_hyperparameters()

    def training_step(self, batch):
        self.log("rollout_steps", torch.tensor(self.rollout_steps, dtype=torch.float32), on_step=False, on_epoch=True)
        for action in self.trainer.profiler.recorded_durations:
            if action.startswith("[LightningModule]LightningTrainer.") and len(self.trainer.profiler.recorded_durations[action]) >= self.trainer.global_step:
                # Only log those trainer actions which are recorded every step
                self.log(action[len("[LightningModule]LightningTrainer."):], self.trainer.profiler.recorded_durations[action][-1])
            elif action.startswith("[_TrainingEpochLoop].train_dataloader_next"):
                # Also log train_dataloader_next time
                self.log(action[len("[_TrainingEpochLoop]."):], self.trainer.profiler.recorded_durations[action][-1])
        temp = adapt_batch_training(batch)
        roll_loss = []
        #torch.cuda.memory._record_memory_history(max_entries=100000)
        for i in range(self.rollout_steps):
            #print(f"temp.x[temp.node_BC] before: {temp.x[temp.node_BC]}")
            node_volume_deltas = torch.zeros_like(temp.node_BC, dtype=temp.x.dtype)
            temp.x[:,-self.dynamic_vars:] = apply_boundary_condition(temp.x[:,-self.dynamic_vars:], 
                                                                temp.BC[:,:,i], temp.node_BC, 
                                                                type_BC=temp.type_BC,
                                                                volume_diff=node_volume_deltas,
                                                                face_BC_area=temp.area[temp.node_BC],
                                                                temporal_res_seconds=10)
            #print(f"temp.x[temp.node_BC] after: {temp.x[temp.node_BC]}")
            volume_deltas = torch.zeros(self.batch_size, dtype=temp.x.dtype)
            for i, sample_volume_deltas in enumerate(torch.split(node_volume_deltas, len(node_volume_deltas) // self.batch_size)):
                true_inflow, true_outflow = torch.maximum(sample_volume_deltas,torch.tensor(0)).sum(), torch.minimum(sample_volume_deltas,torch.tensor(0)).sum()
                self.log(f"true_inflow_{i}", true_inflow, on_step=True)
                self.log(f"true_outflow_{i}", true_outflow, on_step=True)
                volume_deltas[i] = true_inflow+true_outflow
            # Model prediction
            preds = self.model(temp)
            
            temp.x = use_prediction(temp.x, preds, self.model.previous_t)   
            
            if self.rollout_loss or i == (self.rollout_steps-1):
                # Count loss for all steps if rollout_loss is True, otherwise just for final step
                loss = loss_function(preds, temp.y[:,:,i], temp, temp.BC[:,-2:,i+1].mean(1), type_loss=self.type_loss, 
                           only_where_water=self.only_where_water, conservation=self.conservation, 
                           velocity_scaler=self.velocity_scaler, volume_delta=volume_deltas, log_fn=self.log)
                roll_loss.append(loss)       

        loss = torch.stack(roll_loss).mean()
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        #try:
        #    torch.cuda.memory._dump_snapshot(f"cuda-mem-snapshot_{time.time().strftime('%Y%m%d-%H%M%S-%f')[:-3]}.pkl")
        #except Exception as e:
        #    print(f"Failed to capture memory snapshot {e}")
        #torch.cuda.memory._record_memory_history(enabled=None)
        return loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), 
                                lr=self.lr_info['learning_rate'], 
                                weight_decay=self.lr_info['weight_decay'])
        
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, 
                                               step_size=self.lr_info['step_size'], 
                                               gamma=self.lr_info['gamma'])
        return [optimizer], [lr_scheduler]
        
    def validation_step(self, batch, batch_idx):     
        predicted_rollout = rollout_test(self.model, batch)
        real_rollout = batch.y

        # Masking the output to only consider finest scale
        if 'node_ptr' in batch.keys():
            temp = adapt_batch_training(batch)
            mask = self.model._create_scale_mask(temp) == 0
            predicted_rollout = predicted_rollout[mask]
            real_rollout = real_rollout[mask]
        
        assert real_rollout.shape == predicted_rollout.shape, "Real and predicted rollout must have the same dimensions\n"\
                                                f"Intead there is {real_rollout.shape} == {predicted_rollout.shape}"

        val_loss = get_rollout_loss(predicted_rollout, real_rollout, type_loss=self.type_loss, 
                                only_where_water=self.only_where_water).mean()

        # CSI validation
        CSI_005 = get_CSI(predicted_rollout, real_rollout, water_threshold=0.05).nanmean()
        CSI_03 = get_CSI(predicted_rollout, real_rollout, water_threshold=0.3).nanmean()
        
        self.log("val_loss", val_loss, prog_bar=True)
        self.log("val_CSI_005", CSI_005, prog_bar=True)
        self.log("val_CSI_03", CSI_03, prog_bar=False)
    
    def on_validation_epoch_end(self):
        if self.trainer.is_global_zero:  # Only perform once (even if in distributed training)
            slice_3hr = slice(0, 1080)
            temporal_validation_data = [self.trainer.datamodule.temporal_val_dataset.get_slice(ds_idx, slice_3hr) for ds_idx in range(len(self.trainer.datamodule.temporal_val_dataset.dataset_zarrs))]
            temporal_validation_data = torch_geometric.data.Batch.from_data_list(temporal_validation_data)
            predicted_rollout = rollout_test(self.model, temporal_validation_data)
            with open(f"predictions_{time.strftime('%Y-%m-%d-%H%M')}.npz", "wb") as f:
                np.savez_compressed(f, predictions=torch.Tensor.numpy(predicted_rollout, force=True))
            with open(f"predictions_{time.strftime('%Y-%m-%d-%H%M')}.pkl", "wb") as f:
                pickle.dump(predicted_rollout, f)
            # TODO: complete

    def predict_step(self, batch, batch_idx):     
        predicted_rollout = rollout_test(self.model, batch, save_volume_diff=True)
        return [predicted_rollout[batch.ptr[i]:batch.ptr[i+1]] 
                for i in range(batch.num_graphs)]

class ZarrDataset(torch_geometric.data.Dataset):
    def __init__(self, root, transform=None, pre_transform=None, pre_filter=None, dataset_parameters=None, temporal_dataset_parameters=None, selected_node_features=None, selected_edge_features=None, scalers=None, device="cpu", dataset_path="", dataset_names=[], mesh_common_file="", sequential_access=False, reproject_zarrs=True):
        print("Warning: not yet implemented all parameters from dataset.py, create_model_dataset()")
        if device == "cpu":
            print("Warning: using device CPU for dataset")
        self.dataset_parameters = dataset_parameters
        
        self.mem_fs = None

        self.previous_t = temporal_dataset_parameters["previous_t"]
        self.rollout_steps = temporal_dataset_parameters["rollout_steps"]
        self.time_start = temporal_dataset_parameters["previous_t"] - 1 # Override time_start and time_stop to extract a single data object
        self.time_stop = -1
        self.data_slice = slice(*temporal_dataset_parameters["data_slice"]) if temporal_dataset_parameters["data_slice"] is not None else slice(None) # Use whole dataset if data_slice is not provided

        self.selected_node_features = selected_node_features
        self.selected_edge_features = selected_edge_features
        self.scalers = scalers
        
        with open(mesh_common_file, "rb") as f:
            self.mesh_common = pickle.load(f)
        face_coords = xr.DataArray(self.mesh_common.mesh.face_xy, dims=("nFaces","coord"), coords={"nFaces":np.arange(len(self.mesh_common.mesh.face_xy))}) 

        self.device = device
        self.sequential_access = sequential_access
        self.dataset_names = dataset_names
        self.mesh_common_filename = mesh_common_file

        if reproject_zarrs:
            self.dataset_zarrs = []
            indices = {}
            for dataset_name in self.dataset_names:
                parameters = {
                    param: xr.open_dataset(
                        os.path.join(dataset_path, f"{dataset_name}.zarr"),
                        group=param,
                        engine="zarr",
                        chunks={} # Use the chunking defined in the zarr file
                    )[param] for param in ["wd","Vx","Vy","BC"]
                } # Lazy-load all zarr datasets

                # Cut datasets to only include the required time slice
                for param in ["wd","Vx","Vy"]:
                    parameters[param] = parameters[param].sel(time=self.data_slice) # Select only the required time slice
                parameters["BC"] = parameters["BC"].sel(time=self.data_slice)

                ### ISEL METHOD
                if indices == {}:
                    # Only compute indices on first iteration
                    for param in ["wd","Vx","Vy"]:
                        # The code in this for loop was adapted from Google Gemini
                        X, Y = np.meshgrid(parameters[param]["x"], parameters[param]["y"])
                        grid_coords = np.column_stack((X.ravel(),Y.ravel()))
                        tree = scipy.spatial.cKDTree(grid_coords)
                        _, flat_indices = tree.query(face_coords)
                        y_indices, x_indices = np.unravel_index(flat_indices, X.shape)
                        indices[param] = xr.DataArray(np.vstack([x_indices,y_indices])).compute()
                
                reprojected = {param: parameters[param].isel(x=indices[param][0], y=indices[param][1]).rename({"dim_1":"nFaces"}).transpose("nFaces","time") for param in ["wd","Vx","Vy"]}
                ### SEL METHOD
                # reprojected = {param: parameters[param].sel(x=face_coords[:,0], y=face_coords[:,1], method="nearest").transpose("nFaces","time") for param in ["wd","Vx","Vy"]} # Lazily reproject coordinates onto mesh
                ### END SEL METHOD
                for param in reprojected:
                    reprojected[param]["x"] = face_coords[:,0]
                    reprojected[param]["y"] = face_coords[:,1]
                self.dataset_zarrs.append(xr.Dataset({"WD":reprojected["wd"], "VX":reprojected["Vx"], "VY":reprojected["Vy"], "BC": parameters["BC"]}).reset_index("nFaces").reset_coords(drop=True))
        else:
            self.dataset_zarrs = [xr.open_dataset(os.path.join(dataset_path, f"{dataset_name}.zarr")) for dataset_name in self.dataset_names] # Lazy-load all zarr datasets
            #self.dataset_zarrs = [self.load_zarr(os.path.join(dataset_path, f"{dataset_name}.zarr")) for dataset_name in self.dataset_names] # Load all compressed zarr datasets into memory. Omitted as it doesn't seem to be any faster. 
        self.dataset_lengths = [
            ds.WD.shape[1] - (self.previous_t-1) - self.rollout_steps
            for ds in self.dataset_zarrs
        ]
        self.dataset_lengths = [min(800,l) for l in self.dataset_lengths]
        self.start_indices = np.cumsum([0] + self.dataset_lengths[:-1]) # Overall index of the first item of each simulation dataset, treating datasets as if concatenated in order
        
        self._scalers = None

        super().__init__(root, transform, pre_transform, pre_filter)
    
    def get(self, idx):
        """Return temporal_data sample at idx

        Args:
            idx: index of temporal data sample in the concatenated list of samples from all datasets.
        """        
        # Find Zarr data
        dataset_idx = np.searchsorted(self.start_indices, idx, side="right") - 1 # Index in self.dataset_zarrs of the dataset containing the desired item at overall index idx
        internal_idx = idx - self.start_indices[dataset_idx] # Index of desired item within zarr_data
        n_timesteps = self.previous_t + self.rollout_steps
        
        sample_slice = slice(internal_idx, internal_idx + n_timesteps) # Extract only the required part of the Zarr file
        return self.get_slice(dataset_idx, sample_slice)

    def get_slice(self, dataset_idx, sample_slice):
        """Return temporal_data sample from dataset_idx at the timesteps specified by sample_slice
        Args:
            dataset_idx: index of the dataset in self.dataset_zarrs
            sample_slice: slice object specifying the timesteps to extract from the dataset
        """
        # Find mesh data
        data = copy.copy(self.mesh_common) # A new object is created, whose keys all point to the existing (never changing) underlying self.mesh_common object values. Zarr attributes later added to this new data object do not modify self.mesh_common's attributes.
        scalers = get_scalers([data], copy.copy(self.scalers)) if self._scalers is None else self._scalers
        self._scalers = scalers
        zarr_data = self.dataset_zarrs[dataset_idx]  # Dataset zarr file containing zarr data for the desired item

        if self.sequential_access:
            zarr_data.load()

        for data_var in zarr_data.data_vars:
            temporal_slice = np.s_[:, sample_slice] # Construct numpy slice into zarr_data
            # print(f"Getting slice {temporal_slice} for variable {data_var} (custom_slice={custom_slice}) of shape {zarr_data[data_var][temporal_slice].shape}")
            data[data_var] = torch.FloatTensor(zarr_data[data_var][temporal_slice].values) # Extract only the required part of the Zarr file
        # Create x, edge_attr, y
        dataset = create_data_attr([data], scalers=scalers, device=self.device, **self.dataset_parameters, **self.selected_node_features, **self.selected_edge_features)[0]
        # Convert to single temporal data object
        temporal_data = to_temporal(dataset, self.previous_t, self.time_start, self.time_stop, self.rollout_steps)[0]
        temporal_data.time += sample_slice.start # Time correction
        return temporal_data
    
    def len(self):
        return sum(self.dataset_lengths)

    def get_whole_dataset(self, dataset_idx):
        # Find mesh data
        data = self.mesh_common # This copy-by-reference could be dangerous if training becomes multi-threaded
        scalers = get_scalers([data], copy.copy(self.scalers)) if self._scalers is None else self._scalers
        self._scalers = scalers

        zarr_data = self.dataset_zarrs[dataset_idx]

        for data_var in zarr_data.data_vars:
            data[data_var] = torch.FloatTensor(zarr_data[data_var].values)

        dataset = create_data_attr([data], scalers=scalers, device=self.device, **self.dataset_parameters, **self.selected_node_features, **self.selected_edge_features)[0]
        return dataset
    
    def load_zarr(self, zarr_path):
        """Load compressed zarr file into memory without decompressing."""
        src_fs = fsspec.filesystem("file")
        mem_fs = fsspec.filesystem("memory") if self.mem_fs is None else self.mem_fs
        self.mem_fs = mem_fs

        for path in src_fs.find(zarr_path):
            rel = path.removeprefix(os.path.abspath(zarr_path)+"/")
            dst = os.path.join(os.path.basename(zarr_path), rel)
            with src_fs.open(path, "rb") as src:
                with mem_fs.open(dst, "wb") as dstf:
                    dstf.write(src.read())

        return xr.open_dataset(mem_fs.get_mapper(os.path.basename(zarr_path)), engine="zarr")


class DataModule(L.LightningDataModule):
    def __init__(self, temporal_train_dataset, temporal_val_dataset, 
                 batch_size: int = 8, train_dataloader_params: dict = {},
                 val_dataloader_params: dict = {}):
        super().__init__()
        self.batch_size = batch_size
        self.temporal_train_dataset = temporal_train_dataset
        self.temporal_val_dataset = temporal_val_dataset
        self.train_dataloader_params = train_dataloader_params
        self.val_dataloader_params = val_dataloader_params
        self.save_hyperparameters(
            {
                "train_dataset_mesh": [self.temporal_train_dataset.mesh_common_filename, str(self.temporal_train_dataset.mesh_common)],
                "val_dataset_mesh": [self.temporal_val_dataset.mesh_common_filename, str(self.temporal_val_dataset.mesh_common)],
                "train_dataset_lengths": {name: self.temporal_train_dataset.dataset_lengths[i] for i, name in enumerate(self.temporal_train_dataset.dataset_names)},
                "val_dataset_lengths": {name: self.temporal_val_dataset.dataset_lengths[i] for i, name in enumerate(self.temporal_val_dataset.dataset_names)}
            },
            ignore=["temporal_train_dataset","temporal_val_dataset"]
        )
    
    def train_dataloader(self):
        return DataLoader(self.temporal_train_dataset, batch_size=self.batch_size, 
                          **self.train_dataloader_params,
                          shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.temporal_val_dataset, batch_size=self.batch_size, 
                          **self.val_dataloader_params,
                          shuffle=False)

    def setup(self, stage=None):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit" or stage is None:
            self.temporal_train_dataset = self.temporal_train_dataset
            self.temporal_val_dataset = self.temporal_val_dataset

class CurriculumLearning(Callback):
    def __init__(self, max_rollout_steps, mode='epoch', patience=5, patience_buffer=1) -> None:
        '''Curriculum learning callback
        Increases the number of training rollout steps depending on the mode.
        mode: str, options:
            - 'epoch': increases the number of rollout steps every epoch
            - 'loss'  : increases the number of rollout steps when the training loss is below a threshold
            - 'plateau': increases the number of rollout steps when the training loss is not decreasing
        patience: int, number of epochs without improvement before increasing the number of rollout steps
        patience_buffer: int, number of epochs with small improvement that are not considered for the patience counter
        '''
        super().__init__()
        self.max_rollout_steps = max_rollout_steps
        self.mode = mode
        assert self.mode in ['epoch', 'loss', 'plateau'], "Invalid curriculum learning mode. Please choose between 'epoch', 'loss', or 'plateau'"
        self.patience = patience
        self.patience_counter = 0
        self.patience_buffer = patience_buffer
        self.patience_buffer_counter = 0

    def on_train_epoch_start(self, trainer, pl_module):
        if pl_module.curriculum_epoch == 0:
            rollout_steps = self.max_rollout_steps
        else:
            rollout_steps = trainer.current_epoch//pl_module.curriculum_epoch+1
        self._check_steps(pl_module, rollout_steps)

    def _check_steps(self, pl_module, rollout_steps):
        if rollout_steps > self.max_rollout_steps:
            rollout_steps = self.max_rollout_steps
        pl_module.rollout_steps = rollout_steps

class CurriculumBatchSizeFinder(BatchSizeFinder):
    def __init__(self, max_rollout_steps, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_rollout_steps = max_rollout_steps

    def on_fit_start(self, trainer, pl_module):
        pl_module.rollout_steps = self.max_rollout_steps
        self.scale_batch_size(trainer, pl_module)
        pl_module.rollout_steps = 1
