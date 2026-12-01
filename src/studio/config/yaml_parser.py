"""极简 YAML 解析器（配置文件专用）"""

from typing import Any


class SimpleYAMLParser:
    """简单的 YAML 解析器

    精简支持：
    - 基本的 key: value
    - 列表(- item)
    - 嵌套结构
    - 字符串、数字、布尔值、null
    - 注释(# 开头)
    - 引号字符串
    """

    def __init__(self):
        self.lines = []
        self.current_line = 0

    def parse(self, text: str) -> Any:
        """解析 YAML 文本

        Args:
            text: YAML 格式的文本

        Returns:
            解析后的 Python 对象(字典/列表)
        """
        self.lines = text.split("\n")
        self.current_line = 0
        result, _ = self._parse_block(0)
        return result

    def _get_indent(self, line: str) -> int:
        """获取行的缩进级别"""
        return len(line) - len(line.lstrip())

    def _is_empty_or_comment(self, line: str) -> bool:
        """判断是否为空行或注释"""
        stripped = line.strip()
        return not stripped or stripped.startswith("#")

    def _parse_value(self, value: str) -> Any:
        """解析值的类型

        支持：字符串、数字、布尔值、null、空列表、空对象、行内列表、行内字典
        """
        value = value.strip()

        # 空值
        if not value:
            return ""

        # 行内列表 [item1, item2, ...]
        if value.startswith("[") and value.endswith("]"):
            return self._parse_inline_list(value)

        # 行内字典 {key1: value1, key2: value2, ...}
        if value.startswith("{") and value.endswith("}"):
            return self._parse_inline_dict(value)

        # null
        if value.lower() == "null":
            return None

        # 布尔值
        if value.lower() == "true":
            return True
        if value.lower() == "false":
            return False

        # 引号字符串
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            return value[1:-1]

        # 数字
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            pass

        # 普通字符串
        return value

    def _parse_inline_list(self, value: str) -> list:
        """解析行内列表 [item1, item2, ...]"""
        # 去掉首尾的方括号
        content = value[1:-1].strip()

        # 空列表
        if not content:
            return []

        # 分割列表项(简单实现，不处理嵌套)
        items = []
        current_item = ""
        in_quotes = False
        quote_char = None

        for char in content:
            if char in ('"', "'") and (not in_quotes or char == quote_char):
                in_quotes = not in_quotes
                quote_char = char if in_quotes else None
                current_item += char
            elif char == "," and not in_quotes:
                items.append(self._parse_value(current_item.strip()))
                current_item = ""
            else:
                current_item += char

        # 添加最后一项
        if current_item.strip():
            items.append(self._parse_value(current_item.strip()))

        return items

    def _parse_inline_dict(self, value: str) -> dict:
        """解析行内字典 {key1: value1, key2: value2, ...}"""
        # 去掉首尾的花括号
        content = value[1:-1].strip()

        # 空字典
        if not content:
            return {}

        # 分割键值对(简单实现，不处理嵌套)
        result = {}
        current_pair = ""
        in_quotes = False
        quote_char = None

        for char in content:
            if char in ('"', "'") and (not in_quotes or char == quote_char):
                in_quotes = not in_quotes
                quote_char = char if in_quotes else None
                current_pair += char
            elif char == "," and not in_quotes:
                # 解析当前键值对
                if ":" in current_pair:
                    key_val = current_pair.split(":", 1)
                    key = key_val[0].strip()
                    val = key_val[1].strip()
                    result[key] = self._parse_value(val)
                current_pair = ""
            else:
                current_pair += char

        # 添加最后一对
        if current_pair.strip() and ":" in current_pair:
            key_val = current_pair.split(":", 1)
            key = key_val[0].strip()
            val = key_val[1].strip()
            result[key] = self._parse_value(val)

        return result

    def _parse_block(self, base_indent: int) -> tuple:
        """解析一个块(对象或列表)

        Args:
            base_indent: 基础缩进级别

        Returns:
            (解析结果, 消耗的行数)
        """
        result = None
        is_list = False
        list_items = []
        dict_items = {}
        consumed_lines = 0

        while self.current_line < len(self.lines):
            line = self.lines[self.current_line]

            # 跳过空行和注释
            if self._is_empty_or_comment(line):
                self.current_line += 1
                consumed_lines += 1
                continue

            indent = self._get_indent(line)
            stripped = line.strip()

            # 缩进减少，返回上层
            if indent < base_indent:
                break

            # 缩进过大，跳过(由上层递归处理)
            if indent > base_indent:
                break

            # 列表项
            if stripped.startswith("- "):
                is_list = True
                item_content = stripped[2:].strip()

                if ":" in item_content and not item_content.startswith('"'):
                    # 列表项是对象：- key: value
                    self.current_line += 1
                    consumed_lines += 1

                    # 先解析当前行的 key: value
                    item_obj = {}
                    key, val = item_content.split(":", 1)
                    key = key.strip()
                    val = val.strip()

                    if val:
                        item_obj[key] = self._parse_value(val)
                    else:
                        # 值为空，可能有嵌套
                        nested, nested_consumed = self._parse_block(indent + 2)
                        item_obj[key] = nested
                        consumed_lines += nested_consumed

                    # 检查是否有同级的其他字段
                    while self.current_line < len(self.lines):
                        next_line = self.lines[self.current_line]
                        if self._is_empty_or_comment(next_line):
                            self.current_line += 1
                            consumed_lines += 1
                            continue

                        next_indent = self._get_indent(next_line)
                        next_stripped = next_line.strip()

                        if next_indent == indent + 2 and ":" in next_stripped and not next_stripped.startswith("- "):
                            # 同级字段
                            key, val = next_stripped.split(":", 1)
                            key = key.strip()
                            val = val.strip()

                            if val:
                                item_obj[key] = self._parse_value(val)
                            else:
                                self.current_line += 1
                                consumed_lines += 1
                                nested, nested_consumed = self._parse_block(indent + 4)
                                item_obj[key] = nested
                                consumed_lines += nested_consumed
                                continue

                            self.current_line += 1
                            consumed_lines += 1
                        else:
                            break

                    list_items.append(item_obj)
                else:
                    # 列表项是简单值
                    if not item_content:
                        # 空值后面可能有嵌套
                        self.current_line += 1
                        consumed_lines += 1
                        nested, nested_consumed = self._parse_block(indent + 2)
                        list_items.append(nested)
                        consumed_lines += nested_consumed
                    else:
                        list_items.append(self._parse_value(item_content))
                        self.current_line += 1
                        consumed_lines += 1

            # 键值对
            elif ":" in stripped:
                key_val = stripped.split(":", 1)
                key = key_val[0].strip()
                value = key_val[1].strip() if len(key_val) > 1 else ""

                if value:
                    # 有值
                    dict_items[key] = self._parse_value(value)
                    self.current_line += 1
                    consumed_lines += 1
                else:
                    # 无值，检查下一行
                    self.current_line += 1
                    consumed_lines += 1

                    if self.current_line < len(self.lines):
                        next_line = self.lines[self.current_line]

                        # 跳过空行和注释
                        while self.current_line < len(self.lines) and self._is_empty_or_comment(self.lines[self.current_line]):
                            self.current_line += 1
                            consumed_lines += 1

                        if self.current_line < len(self.lines):
                            next_line = self.lines[self.current_line]
                            next_indent = self._get_indent(next_line)

                            if next_indent > indent:
                                # 有嵌套内容
                                nested, nested_consumed = self._parse_block(next_indent)
                                dict_items[key] = nested
                                consumed_lines += nested_consumed
                            else:
                                # 无嵌套，值为空字符串
                                dict_items[key] = ""
                        else:
                            dict_items[key] = ""
            else:
                # 无法识别的行，跳过
                self.current_line += 1
                consumed_lines += 1

        # 返回结果
        if is_list:
            result = list_items
        elif dict_items:
            result = dict_items
        else:
            result = {}

        return result, consumed_lines

    @classmethod
    def load(cls, filepath: str) -> Any:
        """从文件加载 YAML

        Args:
            filepath: YAML 文件路径

        Returns:
            解析后的 Python 对象
        """
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        parser = cls()
        return parser.parse(text)
