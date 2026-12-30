import os
import sys
import hashlib
import subprocess
import importlib.util


def parse_int_list(value):
    """Convert a comma-separated string to integers, accepting empty input and None."""
    if not value or value.lower() == "none":
        return 'None'
    return [int(x) for x in value.split(',')]


def run_script_with_shared_env(file_path, shared_ctx):
    # Resolve the absolute file path.
    file_path = os.path.abspath(file_path)
    
    # Generate a unique module name from a hash of the file path.
    unique_name = hashlib.md5(file_path.encode()).hexdigest()
    
    # Load the target script as a module.
    spec = importlib.util.spec_from_file_location(unique_name, file_path)
    module = importlib.util.module_from_spec(spec)
    
    # Inject the current globals into the target module's namespace.
    module.__dict__.update({"shared_ctx": shared_ctx})
    
    # Set the module's __name__ explicitly to avoid a conflict with __main__.
    module.__name__ = unique_name
    
    # Execute the target module.
    spec.loader.exec_module(module)



class CondaScriptRunner:
    def __init__(self, env_name, verbose=True):
        self.env_name = env_name
        self.verbose = verbose
        self.conda_base = self._detect_conda_base()
        
        # Build the Python executable path for the current operating system.
        if sys.platform.startswith('win'):
            # Windows path layout.
            python_path = os.path.join(self.conda_base, "envs", self.env_name, "python.exe")
        else:
            # Linux/macOS path layout.
            python_path = os.path.join(self.conda_base, "envs", self.env_name, "bin", "python")
        
        # Normalize the path.
        self.python_path = os.path.normpath(python_path)
        
        # Check that the environment exists.
        if not os.path.exists(self.python_path):
            raise EnvironmentError(f"❌ Conda environment '{env_name}' does not exist. Check the environment name.")
    
    def _detect_conda_base(self):
        """Automatically locate the Conda installation directory."""
        try:
            result = subprocess.run(
                ["conda", "info", "--base"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except:
            pass
        
        # Check common installation paths.
        common_paths = [
            "/root/miniconda3",
            "/opt/conda",
            os.path.expanduser("~/miniconda3"),
            "/usr/local/miniconda3",
            os.path.expanduser("~\\Anaconda3"),
            os.path.expanduser("~\\Miniconda3"),
            "C:\\ProgramData\\Anaconda3",
            "C:\\ProgramData\\Miniconda3"
        ]
        
        for path in common_paths:
            if os.path.exists(os.path.join(path, "condabin", "conda")):
                return path
        
        raise EnvironmentError("🚨 Conda installation not found. Specify its path manually.")

    def run_script(self, script_path, config=None):
        """Run a single script in the Conda environment."""
        if not os.path.exists(script_path):
            raise FileNotFoundError(f"Script file not found: {script_path}")
            
        print(f"🚀 Running in the '{self.env_name}' environment: {script_path}")
        
        try:
            command = [self.python_path, script_path]
            if config:  # Check that config is provided and nonempty.
                for key, value in config.items():
                    command.extend([f"--{key}", str(value)])
            
            process = subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            if self.verbose:
                print(f"\n✅ Execution succeeded. Output:")
                print(process.stdout)
            
            else:
                print(f"\n✅ Execution succeeded.")
            
            # if process.stderr:
            #     print(f"⚠️ Warning:\n{process.stderr}")
                
            return process.returncode, process.stdout, process.stderr
        
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Execution failed. Exit code: {e.returncode}")
            print(f"Error output:\n{e.stderr}")
            return e.returncode, e.stdout, e.stderr

# # Usage example.
# if __name__ == "__main__":
#     # Configure the environment and scripts to run.
#     ENV_NAME = "bivga"  # Replace with your environment name.
#     SCRIPTS = [
#         "scripts/example.py",
#         # Add more scripts here...
#     ]
    
#     try:
#         runner = CondaScriptRunner(ENV_NAME, verbose=True)
        
#         for script in SCRIPTS:
#             exit_code, stdout, stderr = runner.run_script(script)
            
#             # Handle the execution result as needed.
#             if exit_code != 0:
#                 print(f"💣 Script {script} failed. Skipping the remaining scripts.")
#                 break
                
#     except Exception as e:
#         print(f"⛔️ Initialization failed: {str(e)}")
