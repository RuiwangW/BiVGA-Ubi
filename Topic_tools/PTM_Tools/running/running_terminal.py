import subprocess
import platform
import shlex


def run_command(command, cwd=None, shell=False):
    """Run a command and handle failures."""
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            shell=shell,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        print(f"Command succeeded: {' '.join(command) if isinstance(command, list) else command}")
        if result.stdout:
            print("Output:", result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {' '.join(command) if isinstance(command, list) else command}")
        print("Error output:", e.stdout)
        raise



def run_command_pro(command, cwd=None, shell=False, conda_env=None, report=False):
    """Run a command in the specified Conda environment and handle failures."""
    try:
        full_cmd = command
        if conda_env is not None:
            # Get the Conda installation path.
            try:
                conda_info = subprocess.check_output(
                    'conda info --base',
                    shell=True,
                    text=True,
                    stderr=subprocess.STDOUT
                ).strip()
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to determine the Conda path: {e.output}") from e

            # Build the activation command for the current operating system.
            current_os = platform.system().lower()
            if current_os == 'windows':
                # Activate on Windows.
                conda_base = conda_info.strip('"')
                activate_script = f'"{conda_base}\\Scripts\\activate.bat"'
                activate_cmd = f'{activate_script} {conda_env} && '
            else:
                # Activate on Linux/macOS.
                conda_base = conda_info.strip('"')
                conda_sh = f'{conda_base}/etc/profile.d/conda.sh'
                activate_cmd = f'source "{conda_sh}" && conda activate {conda_env} && '

            # Convert the command to a string and handle escaping.
            if isinstance(command, list):
                cmd_str = ' '.join(shlex.quote(arg) for arg in command)
            else:
                cmd_str = command
            full_cmd = activate_cmd + cmd_str
            shell = True  # Force shell execution.
        
        if report:
            print(f"Running command: {full_cmd}")
        
        result = subprocess.run(
            full_cmd,
            cwd=cwd,
            shell=shell,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )
        if report:
            print(f"Command succeeded: {full_cmd}")
        
        if result.stdout and report:
            print("Output:", result.stdout)
        
        return result.stdout  # Return standard output.
            
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {full_cmd}")
        print("Error output:", e.stdout)
        raise