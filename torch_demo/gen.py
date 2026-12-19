# 说明模拟pytorch代码生成过程
operators = ["add", "sub", "mul"]

template = """
int {name}(int a, int b) {{
    return a {symbol} b;
}}
"""

symbols = {
    "add": "+",
    "sub": "-",
    "mul": "*"
}

with open("operators.cpp", "w") as f:
    for name in operators:
        code = template.format(
            name=name,
            symbol=symbols[name]
        )
        f.write(code)

print("代码生成完成")