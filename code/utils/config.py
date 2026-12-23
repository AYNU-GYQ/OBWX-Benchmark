"""
配置加载工具
支持：
    - 统一使用 pathlib API
    - 健壮的异常捕获（YAMLError, KeyError, PermissionError）
    - 多路径查找（支持项目结构调整）
    - 友好的错误提示
"""

import os
import sys
import yaml
from pathlib import Path
from typing import Optional, Dict, Any


def _find_config_file(config_path: Optional[Path] = None) -> Path:
    """
    查找配置文件，支持多种路径
    
    查找顺序：
        1. 用户指定的路径
        2. 当前文件所在目录的父目录（默认）
        3. 当前工作目录
        4. 当前工作目录的父目录
    """
    if config_path is not None:
        config_path = Path(config_path)
        if config_path.exists():
            return config_path
    
    # 默认：项目根目录（utils/ 的父目录）
    default_path = Path(__file__).parent.parent / "config.yaml"
    if default_path.exists():
        return default_path
    
    # 兜底：当前工作目录
    cwd_path = Path.cwd() / "config.yaml"
    if cwd_path.exists():
        return cwd_path
    
    # 再兜底：当前工作目录的父目录
    parent_path = Path.cwd().parent / "config.yaml"
    if parent_path.exists():
        return parent_path
    
    raise FileNotFoundError(
        f"Configuration file 'config.yaml' not found.\n"
        f"Searched locations:\n"
        f"  - {default_path}\n"
        f"  - {cwd_path}\n"
        f"  - {parent_path}\n"
        f"  - (user specified: {config_path})"
    )


def _safe_get(config: Dict[str, Any], keys: list, default=None):
    """
    安全读取嵌套字典键，返回默认值或抛出友好错误
    """
    for key in keys:
        if not isinstance(config, dict):
            return default
        if key not in config:
            raise KeyError(
                f"Missing required configuration key: '{key}'\n"
                f"Full path: {' -> '.join(keys)}\n"
                f"Available keys at this level: {list(config.keys()) if isinstance(config, dict) else 'not a dict'}"
            )
        config = config[key]
    return config


def get_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    加载配置文件并创建输出目录
    
    Args:
        config_path: 配置文件路径，默认自动查找
    
    Returns:
        dict: 配置字典
    
    Raises:
        FileNotFoundError: 配置文件不存在
        yaml.YAMLError: 配置文件格式错误
        KeyError: 配置缺少必要字段
        PermissionError: 无法创建输出目录
        OSError: 其他系统错误
    """
    try:
        config_path = _find_config_file(config_path)
    except FileNotFoundError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)
    
    # 加载 YAML
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(
            f"❌ YAML parsing error in {config_path}:\n"
            f"   {e}\n"
            f"   Please check the syntax of your config.yaml file.",
            file=sys.stderr
        )
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error reading config file {config_path}: {e}", file=sys.stderr)
        sys.exit(1)
    
    if config is None:
        print(f"❌ Config file {config_path} is empty.", file=sys.stderr)
        sys.exit(1)
    
    # 安全读取必要配置并创建目录
    try:
        # 使用安全读取获取路径
        output_paths = {
            'model_save_path': _safe_get(config, ['output', 'model_save_path']),
            'results_path': _safe_get(config, ['output', 'results_path']),
            'logs_path': _safe_get(config, ['output', 'logs_path']),
        }
        data_paths = {
            'raw_root': _safe_get(config, ['data', 'raw_root']),
            'processed_root': _safe_get(config, ['data', 'processed_root']),
        }
        
        # 创建所有目录
        for name, path in {**output_paths, **data_paths}.items():
            if path:
                try:
                    Path(path).mkdir(parents=True, exist_ok=True)
                except PermissionError as e:
                    print(
                        f"❌ Permission denied while creating directory: {path}\n"
                        f"   {e}\n"
                        f"   Please check write permissions for this path.",
                        file=sys.stderr
                    )
                    sys.exit(1)
                except OSError as e:
                    print(
                        f"❌ Failed to create directory: {path}\n"
                        f"   {e}",
                        file=sys.stderr
                    )
                    sys.exit(1)
    
    except KeyError as e:
        print(
            f"❌ {e}\n"
            f"   Please ensure your config.yaml has the required structure.\n"
            f"   Required sections:\n"
            f"     - output.model_save_path\n"
            f"     - output.results_path\n"
            f"     - output.logs_path\n"
            f"     - data.raw_root\n"
            f"     - data.processed_root",
            file=sys.stderr
        )
        sys.exit(1)
    
    # 打印配置加载信息
    print(f"✅ Config loaded from: {config_path}")
    
    return config