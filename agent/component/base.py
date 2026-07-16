#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
================================================================================
Component 基类与参数基类
================================================================================

【这个文件是干什么的？】
  定义所有画布节点共享的底层抽象：参数对象 `ComponentParamBase` 和执行对象
  `ComponentBase`。前者负责保存/校验配置，后者负责输入解析、输出写入、异常处理和
  调用生命周期。

【在项目中的角色】
  - 这是 `agent/component/` 目录里最核心的基础设施文件。
  - 几乎所有具体节点（Begin、LLM、Message、Loop 等）都会继承这里的基类。

【几个初学者需要知道的概念】
  - Component 是画布里的节点；Param 是这个节点的配置对象。
  - 节点输入既可能是字面量，也可能是变量引用，如 `{llm_0@content}`。
  - 运行时会先解析输入，再执行 `_invoke()`，最后把结果写回 outputs。

【谁调用它？】
  - 所有 `agent.component.*` 组件类。
  - `agent.canvas.Graph.load()` 会实例化这里的子类。
================================================================================
"""

import asyncio
import builtins
import json
import logging
import os
import re
import time
from abc import ABC
from typing import Any, List, Union

import pandas as pd

from agent import settings
from common.connection_utils import timeout


from common.misc_utils import thread_pool_exec

_logger = logging.getLogger(__name__)

_FEEDED_DEPRECATED_PARAMS = "_feeded_deprecated_params"
_DEPRECATED_PARAMS = "_deprecated_params"
_USER_FEEDED_PARAMS = "_user_feeded_params"
_IS_RAW_CONF = "_is_raw_conf"


class ComponentParamBase(ABC):
    """所有组件参数对象的公共基类。"""
    def __init__(self):
        """初始化实例并准备运行所需状态。"""
        self.message_history_window_size = 13
        self.inputs = {}
        self.outputs = {}
        self.description = ""
        self.max_retries = 0
        self.delay_after_error = 2.0
        self.exception_method = None
        self.exception_default_value = None
        self.exception_goto = None
        self.debug_inputs = {}

    def set_name(self, name: str):
        """设置`name`。"""
        self._name = name
        return self

    def check(self):
        """处理 `check` 相关逻辑。"""
        raise NotImplementedError("Parameter Object should be checked.")

    @classmethod
    def _get_or_init_deprecated_params_set(cls):
        """获取`or init deprecated params set`。"""
        if not hasattr(cls, _DEPRECATED_PARAMS):
            setattr(cls, _DEPRECATED_PARAMS, set())
        return getattr(cls, _DEPRECATED_PARAMS)

    def _get_or_init_feeded_deprecated_params_set(self, conf=None):
        """获取`or init feeded deprecated params set`。"""
        if not hasattr(self, _FEEDED_DEPRECATED_PARAMS):
            if conf is None:
                setattr(self, _FEEDED_DEPRECATED_PARAMS, set())
            else:
                setattr(
                    self,
                    _FEEDED_DEPRECATED_PARAMS,
                    set(conf[_FEEDED_DEPRECATED_PARAMS]),
                )
        return getattr(self, _FEEDED_DEPRECATED_PARAMS)

    def _get_or_init_user_feeded_params_set(self, conf=None):
        """获取`or init user feeded params set`。"""
        if not hasattr(self, _USER_FEEDED_PARAMS):
            if conf is None:
                setattr(self, _USER_FEEDED_PARAMS, set())
            else:
                setattr(self, _USER_FEEDED_PARAMS, set(conf[_USER_FEEDED_PARAMS]))
        return getattr(self, _USER_FEEDED_PARAMS)

    def get_user_feeded(self):
        """获取`user feeded`。"""
        return self._get_or_init_user_feeded_params_set()

    def get_feeded_deprecated_params(self):
        """获取`feeded deprecated params`。"""
        return self._get_or_init_feeded_deprecated_params_set()

    @property
    def _deprecated_params_set(self):
        """处理 `_deprecated_params_set` 相关逻辑。"""
        return {name: True for name in self.get_feeded_deprecated_params()}

    def __str__(self):
        """返回对象的字符串表示。"""
        def _serialize_default(obj):
            """序列化`default`。"""
            if callable(obj):
                return None
            logging.warning("ComponentParamBase.__str__: JSON fallback via str() for type=%s", type(obj).__name__)
            return str(obj)

        return json.dumps(self.as_dict(), ensure_ascii=False, default=_serialize_default)

    def as_dict(self):
        """处理 `as_dict` 相关逻辑。"""
        def _recursive_convert_obj_to_dict(obj):
            """处理 `_recursive_convert_obj_to_dict` 相关逻辑。"""
            ret_dict = {}
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict) or (v and type(v).__name__ not in dir(builtins)):
                        ret_dict[k] = _recursive_convert_obj_to_dict(v)
                    else:
                        ret_dict[k] = v
                return ret_dict

            for attr_name in list(obj.__dict__):
                if attr_name in [_FEEDED_DEPRECATED_PARAMS, _DEPRECATED_PARAMS, _USER_FEEDED_PARAMS, _IS_RAW_CONF]:
                    continue
                # 读取属性
                attr = getattr(obj, attr_name)
                if isinstance(attr, pd.DataFrame):
                    ret_dict[attr_name] = attr.to_dict()
                    continue
                if isinstance(attr, dict) or (attr and type(attr).__name__ not in dir(builtins)):
                    ret_dict[attr_name] = _recursive_convert_obj_to_dict(attr)
                else:
                    ret_dict[attr_name] = attr

            return ret_dict

        return _recursive_convert_obj_to_dict(self)

    def update(self, conf, allow_redundant=False):
        """处理 `update` 相关逻辑。"""
        update_from_raw_conf = conf.get(_IS_RAW_CONF, True)
        if update_from_raw_conf:
            deprecated_params_set = self._get_or_init_deprecated_params_set()
            feeded_deprecated_params_set = self._get_or_init_feeded_deprecated_params_set()
            user_feeded_params_set = self._get_or_init_user_feeded_params_set()
            setattr(self, _IS_RAW_CONF, False)
        else:
            feeded_deprecated_params_set = self._get_or_init_feeded_deprecated_params_set(conf)
            user_feeded_params_set = self._get_or_init_user_feeded_params_set(conf)

        def _recursive_update_param(param, config, depth, prefix):
            """处理 `_recursive_update_param` 相关逻辑。"""
            if depth > settings.PARAM_MAXDEPTH:
                raise ValueError("Param define nesting too deep!!!, can not parse it")

            inst_variables = param.__dict__
            redundant_attrs = []
            for config_key, config_value in config.items():
                # 配置里多出来的、类上原本没有的属性
                if config_key not in inst_variables:
                    if not update_from_raw_conf and config_key.startswith("_"):
                        setattr(param, config_key, config_value)
                    else:
                        setattr(param, config_key, config_value)
                        # 如需恢复冗余字段收集逻辑，可重新启用这一行。
                    continue

                full_config_key = f"{prefix}{config_key}"

                if update_from_raw_conf:
                    # 记录用户实际传入的参数
                    user_feeded_params_set.add(full_config_key)

                    # 若该参数已标记为废弃，记入「用户仍在使用的废弃参数」集合
                    if full_config_key in deprecated_params_set:
                        feeded_deprecated_params_set.add(full_config_key)

                # 已声明、可识别的属性
                attr = getattr(param, config_key)
                if type(attr).__name__ in dir(builtins) or attr is None:
                    setattr(param, config_key, config_value)

                else:
                    # 嵌套对象：递归写入子属性
                    sub_params = _recursive_update_param(attr, config_value, depth + 1, prefix=f"{prefix}{config_key}.")
                    setattr(param, config_key, sub_params)

            if not allow_redundant and redundant_attrs:
                raise ValueError(f"cpn `{getattr(self, '_name', type(self))}` has redundant parameters: `{[redundant_attrs]}`")

            return param

        return _recursive_update_param(param=self, config=conf, depth=0, prefix="")

    def extract_not_builtin(self):
        """处理 `extract_not_builtin` 相关逻辑。"""
        def _get_not_builtin_types(obj):
            """获取`not builtin types`。"""
            ret_dict = {}
            for variable in obj.__dict__:
                attr = getattr(obj, variable)
                if attr and type(attr).__name__ not in dir(builtins):
                    ret_dict[variable] = _get_not_builtin_types(attr)

            return ret_dict

        return _get_not_builtin_types(self)

    def validate(self):
        """处理 `validate` 相关逻辑。"""
        self.builtin_types = dir(builtins)
        self.func = {
            "ge": self._greater_equal_than,
            "le": self._less_equal_than,
            "in": self._in,
            "not_in": self._not_in,
            "range": self._range,
        }
        home_dir = os.path.abspath(os.path.dirname(os.path.realpath(__file__)))
        param_validation_path_prefix = home_dir + "/param_validation/"

        param_name = type(self).__name__
        param_validation_path = "/".join([param_validation_path_prefix, param_name + ".json"])

        validation_json = None

        try:
            with open(param_validation_path, "r") as fin:
                validation_json = json.loads(fin.read())
        except BaseException:
            return

        self._validate_param(self, validation_json)

    def _validate_param(self, param_obj, validation_json):
        """校验内部配置内容。"""
        default_section = type(param_obj).__name__
        var_list = param_obj.__dict__

        for variable in var_list:
            attr = getattr(param_obj, variable)

            if type(attr).__name__ in self.builtin_types or attr is None:
                if variable not in validation_json:
                    continue

                validation_dict = validation_json[default_section][variable]
                value = getattr(param_obj, variable)
                value_legal = False

                for op_type in validation_dict:
                    if self.func[op_type](value, validation_dict[op_type]):
                        value_legal = True
                        break

                if not value_legal:
                    raise ValueError("Please check runtime conf, {} = {} does not match user-parameter restriction".format(variable, value))

            elif variable in validation_json:
                self._validate_param(attr, validation_json)

    @staticmethod
    def check_string(param, description):
        """检查`string`。"""
        if type(param).__name__ not in ["str"]:
            raise ValueError(description + " {} not supported, should be string type".format(param))

    @staticmethod
    def check_empty(param, description):
        """检查`empty`。"""
        if not param:
            raise ValueError(description + " does not support empty value.")

    @staticmethod
    def check_positive_integer(param, description):
        """检查`positive integer`。"""
        if type(param).__name__ not in ["int", "long"] or param <= 0:
            raise ValueError(description + " {} not supported, should be positive integer".format(param))

    @staticmethod
    def check_positive_number(param, description):
        """检查`positive number`。"""
        if type(param).__name__ not in ["float", "int", "long"] or param <= 0:
            raise ValueError(description + " {} not supported, should be positive numeric".format(param))

    @staticmethod
    def check_nonnegative_number(param, description):
        """检查`nonnegative number`。"""
        if type(param).__name__ not in ["float", "int", "long"] or param < 0:
            raise ValueError(description + " {} not supported, should be non-negative numeric".format(param))

    @staticmethod
    def check_decimal_float(param, description):
        """检查`decimal float`。"""
        if type(param).__name__ not in ["float", "int"] or param < 0 or param > 1:
            raise ValueError(description + " {} not supported, should be a float number in range [0, 1]".format(param))

    @staticmethod
    def check_boolean(param, description):
        """检查`boolean`。"""
        if type(param).__name__ != "bool":
            raise ValueError(description + " {} not supported, should be bool type".format(param))

    @staticmethod
    def check_open_unit_interval(param, description):
        """检查`open unit interval`。"""
        if type(param).__name__ not in ["float"] or param <= 0 or param >= 1:
            raise ValueError(description + " should be a numeric number between 0 and 1 exclusively")

    @staticmethod
    def check_valid_value(param, description, valid_values):
        """检查`valid value`。"""
        if param not in valid_values:
            raise ValueError(description + " {} is not supported, it should be in {}".format(param, valid_values))

    @staticmethod
    def check_defined_type(param, description, types):
        """检查`defined type`。"""
        if type(param).__name__ not in types:
            raise ValueError(description + " {} not supported, should be one of {}".format(param, types))

    @staticmethod
    def check_and_change_lower(param, valid_list, description=""):
        """检查`and change lower`。"""
        if type(param).__name__ != "str":
            raise ValueError(description + " {} not supported, should be one of {}".format(param, valid_list))

        lower_param = param.lower()
        if lower_param in valid_list:
            return lower_param
        else:
            raise ValueError(description + " {} not supported, should be one of {}".format(param, valid_list))

    @staticmethod
    def _greater_equal_than(value, limit):
        """处理 `_greater_equal_than` 相关逻辑。"""
        return value >= limit - settings.FLOAT_ZERO

    @staticmethod
    def _less_equal_than(value, limit):
        """处理 `_less_equal_than` 相关逻辑。"""
        return value <= limit + settings.FLOAT_ZERO

    @staticmethod
    def _range(value, ranges):
        """处理 `_range` 相关逻辑。"""
        in_range = False
        for left_limit, right_limit in ranges:
            if left_limit - settings.FLOAT_ZERO <= value <= right_limit + settings.FLOAT_ZERO:
                in_range = True
                break

        return in_range

    @staticmethod
    def _in(value, right_value_list):
        """处理 `_in` 相关逻辑。"""
        return value in right_value_list

    @staticmethod
    def _not_in(value, wrong_value_list):
        """处理 `_not_in` 相关逻辑。"""
        return value not in wrong_value_list

    def _warn_deprecated_param(self, param_name, description):
        """处理 `_warn_deprecated_param` 相关逻辑。"""
        if self._deprecated_params_set.get(param_name):
            logging.warning(f"{description} {param_name} is deprecated and ignored in this version.")

    def _warn_to_deprecate_param(self, param_name, description, new_param):
        """处理 `_warn_to_deprecate_param` 相关逻辑。"""
        if self._deprecated_params_set.get(param_name):
            logging.warning(f"{description} {param_name} will be deprecated in future release; please use {new_param} instead.")
            return True
        return False


class ComponentBase(ABC):
    """所有画布组件的公共执行基类。"""
    component_name: str
    thread_limiter = asyncio.Semaphore(int(os.environ.get("MAX_CONCURRENT_CHATS", 10)))
    # 匹配 `cpn_id@var_nm` / `sys.var_nm` / `env.var_nm` 这三类模板引用。
    # `cpn_id` 允许下划线（如前端生成的 `userfillup_abc`）和冒号
    # （如历史 DSL 的 `UserFillUp:CateInput`）。
    variable_ref_patt = r"\{* *\{([a-zA-Z0-9_:]+@[A-Za-z0-9_.-]+|sys\.[A-Za-z0-9_.]+|env\.[A-Za-z0-9_.]+)\} *\}*"
    variable_ref_patt_re = re.compile(variable_ref_patt, flags=re.IGNORECASE | re.DOTALL)
    iteration_alias_patt = r"\{* *\{(item|index|result)\} *\}*"
    iteration_alias_patt_re = re.compile(iteration_alias_patt, flags=re.IGNORECASE | re.DOTALL)

    def __str__(self):
        """
        把组件序列化为 DSL 中 `obj` 字段所需的 JSON 结构。

        {
            "component_name": "Begin",
            "params": {}
        }
        """
        return """{{
            "component_name": "{}",
            "params": {}
        }}""".format(self.component_name, self._param)

    def __init__(self, canvas, id, param: ComponentParamBase):
        """初始化实例并准备运行所需状态。"""
        from agent.canvas import Graph  # 局部导入，避免循环依赖。

        assert isinstance(canvas, Graph), "canvas must be an instance of Canvas"
        self._canvas = canvas
        self._id = id
        self._param = param
        self._param.check()

    def is_canceled(self) -> bool:
        """判断 `canceled` 是否满足条件。"""
        return self._canvas.is_canceled()

    def check_if_canceled(self, message: str = "") -> bool:
        """检查`if canceled`。"""
        if self.is_canceled():
            task_id = getattr(self._canvas, "task_id", "unknown")
            log_message = f"Task {task_id} has been canceled"
            if message:
                log_message += f" during {message}"
            logging.info(log_message)
            self.set_output("_ERROR", "Task has been canceled")
            return True
        return False

    def invoke(self, **kwargs) -> dict[str, Any]:
        """处理 `invoke` 相关逻辑。"""
        self.set_output("_created_time", time.perf_counter())
        try:
            self._invoke(**kwargs)
        except Exception as e:
            if self.get_exception_default_value():
                self.set_exception_default_value()
            else:
                self.set_output("_ERROR", str(e))
            logging.exception(e)
        self._param.debug_inputs = {}
        self.set_output("_elapsed_time", time.perf_counter() - self.output("_created_time"))
        return self.output()

    async def invoke_async(self, **kwargs) -> dict[str, Any]:
        """
        组件异步调用封装。

        优先执行协程版 `_invoke_async`；如果子类只实现了同步 `_invoke`，
        则回退到线程池执行，同时保持和 `invoke()` 一致的计时与错误处理行为。
        """
        self.set_output("_created_time", time.perf_counter())
        try:
            if self.check_if_canceled("Component processing"):
                return

            fn_async = getattr(self, "_invoke_async", None)
            if fn_async and asyncio.iscoroutinefunction(fn_async):
                await fn_async(**kwargs)
            elif asyncio.iscoroutinefunction(self._invoke):
                await self._invoke(**kwargs)
            else:
                await thread_pool_exec(self._invoke, **kwargs)
        except Exception as e:
            if self.get_exception_default_value():
                self.set_exception_default_value()
            else:
                self.set_output("_ERROR", str(e))
            logging.exception(e)
        self._param.debug_inputs = {}
        self.set_output("_elapsed_time", time.perf_counter() - self.output("_created_time"))
        return self.output()

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs):
        """处理 `_invoke` 相关逻辑。"""
        raise NotImplementedError()

    def output(self, var_nm: str = None) -> Union[dict[str, Any], Any]:
        """处理 `output` 相关逻辑。"""
        if var_nm:
            return self._param.outputs.get(var_nm, {}).get("value", "")
        return {k: o.get("value") for k, o in self._param.outputs.items()}

    def set_output(self, key: str, value: Any):
        """设置`output`。"""
        if key not in self._param.outputs:
            self._param.outputs[key] = {"value": None, "type": str(type(value))}
        self._param.outputs[key]["value"] = value

    def error(self):
        """处理 `error` 相关逻辑。"""
        return self._param.outputs.get("_ERROR", {}).get("value")

    def reset(self, only_output=False):
        """重置当前对象的运行状态。"""
        outputs: dict = self._param.outputs  # 为了更好的性能。
        for k in outputs.keys():
            outputs[k]["value"] = None
        if only_output:
            return

        inputs: dict = self._param.inputs  # 为了更好的性能。
        for k in inputs.keys():
            inputs[k]["value"] = None
        self._param.debug_inputs = {}

    def get_input(self, key: str = None) -> Union[Any, dict[str, Any]]:
        """获取`input`。"""
        if key:
            return self._param.inputs.get(key, {}).get("value")

        res = {}
        input_elements = self.get_input_elements()
        _logger.debug(
            "[Base] Component '%s' (%s) resolving inputs. Input element keys: %s",
            self._id,
            self.component_name,
            list(input_elements.keys()),
        )
        for var, o in input_elements.items():
            v = self.get_param(var)
            if v is None:
                _logger.debug("[Base]   var '%s': param is None, skipping", var)
                continue
            if isinstance(v, str) and self._canvas.is_reff(v):
                resolved = self._canvas.get_variable_value(v)
                self.set_input_value(var, resolved)
                _logger.debug("[Base]   var '%s': resolved ref '%s' -> %s", var, v, json.dumps(resolved, ensure_ascii=False, default=str)[:200])
            elif isinstance(v, str) and self.variable_ref_patt_re.search(v):
                elements = self.get_input_elements_from_text(v)
                kv = {k: e.get("value", "") for k, e in elements.items()}
                self.set_input_value(var, self.string_format(v, kv))
                _logger.debug("[Base]   var '%s': resolved text refs '%s' -> %s", var, v, json.dumps(kv, ensure_ascii=False, default=str)[:200])
            else:
                self.set_input_value(var, v)
                _logger.debug("[Base]   var '%s': literal value -> %s", var, json.dumps(v, ensure_ascii=False, default=str)[:200])
            res[var] = self.get_input_value(var)
        return res

    def get_input_values(self) -> Union[Any, dict[str, Any]]:
        """获取`input values`。"""
        if self._param.debug_inputs:
            return self._param.debug_inputs

        return {var: self.get_input_value(var) for var, o in self.get_input_elements().items()}

    def _resolve_iteration_alias_ref(self, exp: str) -> str | None:
        """解析内部依赖或引用关系。"""
        if exp not in {"item", "index", "result"}:
            return None

        parent = self.get_parent()
        if not parent or parent.component_name.lower() != "iteration":
            return None

        for cid, cpn in self._canvas.components.items():
            if cpn.get("parent_id") != parent._id:
                continue
            if cpn["obj"].component_name.lower() != "iterationitem":
                continue
            return f"{cid}@{exp}"

        return None

    def get_input_elements_from_text(self, txt: str) -> dict[str, dict[str, str]]:
        """获取`input elements from text`。"""
        res = {}
        for r in self.variable_ref_patt_re.finditer(txt):
            exp = r.group(1)
            # 这里使用 `maxsplit=1` 做防御式处理：虽然当前正则已经限制了 `var_nm`
            # 的字符范围，但如果未来放宽规则，或有非正则路径直接调用这里，也不应
            # 因为变量尾部包含额外的 `@` 而触发 `ValueError`。
            cpn_id, var_nm = exp.split("@", 1) if exp.find("@") > 0 else ("", exp)
            res[exp] = {
                "name": (self._canvas.get_component_name(cpn_id) + f"@{var_nm}") if cpn_id else exp,
                "value": self._canvas.get_variable_value(exp),
                "_retrieval": self._canvas.get_variable_value(f"{cpn_id}@_references") if cpn_id else None,
                "_cpn_id": cpn_id,
            }
        for r in self.iteration_alias_patt_re.finditer(txt):
            exp = r.group(1)
            if exp in res:
                continue
            ref = self._resolve_iteration_alias_ref(exp)
            if not ref:
                continue
            cpn_id, var_nm = ref.split("@", 1)
            res[exp] = {
                "name": (self._canvas.get_component_name(cpn_id) + f"@{var_nm}"),
                "value": self._canvas.get_variable_value(ref),
                "_retrieval": self._canvas.get_variable_value(f"{cpn_id}@_references"),
                "_cpn_id": cpn_id,
            }
        return res

    def get_input_elements(self) -> dict[str, Any]:
        """获取`input elements`。"""
        return self._param.inputs

    def get_input_form(self) -> dict[str, dict]:
        """获取`input form`。"""
        return self._param.get_input_form()

    def set_input_value(self, key: str, value: Any) -> None:
        """设置`input value`。"""
        if key not in self._param.inputs:
            self._param.inputs[key] = {"value": None}
        self._param.inputs[key]["value"] = value

    def get_input_value(self, key: str) -> Any:
        """获取`input value`。"""
        if key not in self._param.inputs:
            return None
        return self._param.inputs[key].get("value")

    @staticmethod
    def be_output(v):
        """处理 `be_output` 相关逻辑。"""
        return pd.DataFrame([{"content": v}])

    def get_component_name(self, cpn_id) -> str:
        """获取`component name`。"""
        return self._canvas.get_component(cpn_id)["obj"].component_name.lower()

    def get_param(self, name):
        """获取`param`。"""
        if hasattr(self._param, name):
            return getattr(self._param, name)
        return None

    def debug(self, **kwargs):
        """执行调试调用逻辑。"""
        return self._invoke(**kwargs)

    def get_parent(self) -> Union[object, None]:
        """获取`parent`。"""
        pid = self._canvas.get_component(self._id).get("parent_id")
        if not pid:
            return None
        return self._canvas.get_component(pid)["obj"]

    def get_upstream(self) -> List[str]:
        """获取`upstream`。"""
        cpn_nms = self._canvas.get_component(self._id)["upstream"]
        return cpn_nms

    def get_downstream(self) -> List[str]:
        """获取`downstream`。"""
        cpn_nms = self._canvas.get_component(self._id)["downstream"]
        return cpn_nms

    @staticmethod
    def string_format(content: str, kv: dict[str, str]) -> str:
        """处理 `string_format` 相关逻辑。"""
        for n, v in kv.items():

            def repl(_match, val=v):
                """处理 `repl` 相关逻辑。"""
                return str(val) if val is not None else ""

            content = re.sub(r"\{%s\}" % re.escape(n), repl, content)
        return content

    def exception_handler(self):
        """处理 `exception_handler` 相关逻辑。"""
        if not self._param.exception_method:
            return None
        return {"goto": self._param.exception_goto, "default_value": self._param.exception_default_value}

    def get_exception_default_value(self):
        """获取`exception default value`。"""
        if self._param.exception_method != "comment":
            return ""
        return self._param.exception_default_value

    def set_exception_default_value(self):
        """设置`exception default value`。"""
        self.set_output("result", self.get_exception_default_value())

    def thoughts(self) -> str:
        """返回当前运行状态说明。"""
        raise NotImplementedError()
