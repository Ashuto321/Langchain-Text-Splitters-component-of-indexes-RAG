from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text ="""

# Simple Python Calculator

This is a basic calculator program written in Python.

## Features

- Addition
- Subtraction
- Multiplication
- Division

## Python Code

```python
def calculator():
    print("Simple Calculator")

    num1 = float(input("Enter first number: "))
    op = input("Enter operator (+, -, *, /): ")
    num2 = float(input("Enter second number: "))

    if op == "+":
        print("Result:", num1 + num2)

    elif op == "-":
        print("Result:", num1 - num2)

    elif op == "*":
        print("Result:", num1 * num2)

    elif op == "/":
        if num2 != 0:
            print("Result:", num1 / num2)
        else:
            print("Division by zero is not allowed")

    else:
        print("Invalid operator")

calculator()
```

## Example Output

```text
Simple Calculator
Enter first number: 10
Enter operator (+, -, *, /): *
Enter second number: 5
Result: 50.0
```
"""

splitter = RecursiveCharacterTextSplitter.from_language(
    language= Language.MARKDOWN,
    chunk_size= 100,
    chunk_overlap=0
)

response = splitter.split_text(text)

print(response)
print(response[0])
