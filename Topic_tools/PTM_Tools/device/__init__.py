import pynvml

def select_idle_gpus(num_gpus=1, max_mem_usage=0.2):
    """
    Select the requested number of idle GPUs.
    
    Args:
        num_gpus (int): Number of idle GPUs to select. Defaults to 1.
        max_mem_usage (float): Maximum GPU memory utilization threshold. Defaults to 0.2 (20%).
        
    Returns:
        list: Indices of the selected GPUs.
        
    Raises:
        RuntimeError: Not enough idle GPUs are available.
    """
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    
    # Check the status of all GPUs.
    idle_gpus = []  # Indices of idle GPUs.
    
    for index in range(device_count):
        try:
            device = pynvml.nvmlDeviceGetHandleByIndex(index)
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(device)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(device)
            
            # Calculate GPU memory utilization.
            mem_usage_ratio = memory_info.used / memory_info.total
            
            # Treat a GPU as idle if its memory usage is below the threshold.
            if mem_usage_ratio < max_mem_usage:
                # GPUs below the memory threshold remain eligible even if processes are running.
                idle_gpus.append(index)
        except pynvml.NVMLError as e:
            print(f"Warning: Failed to check GPU {index} status: {str(e)}")
            # Skip GPUs whose status checks failed.
    
    # Prefer GPUs with lower indices.
    selected = sorted(idle_gpus)[:num_gpus]  # Sort by index and take the first num_gpus.
    
    # Check that enough GPUs are available.
    if len(selected) < num_gpus:
        pynvml.nvmlShutdown()
        raise RuntimeError(
            f"Require {num_gpus} idle GPU(s) (mem usage < {max_mem_usage*100:.0f}%), " 
            f"but only {len(idle_gpus)} available: {idle_gpus}"
        )
    
    pynvml.nvmlShutdown()
    return selected

# Example usage:
# device = f"cuda:{select_idle_gpus()[0]}"
# print(f"Using device: {device}")



