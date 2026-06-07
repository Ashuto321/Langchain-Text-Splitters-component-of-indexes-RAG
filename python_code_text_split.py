from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """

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

"""
splitter = RecursiveCharacterTextSplitter.from_language(
    language= Language.PYTHON,
    chunk_size= 100,
    chunk_overlap=0
)


chunk = splitter.split_text(text)

print(chunk)
print(chunk[1])