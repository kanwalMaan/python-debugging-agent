from tools import get_package_info

result = get_package_info.invoke({
    "package_name": "kanwal-demo-missing-package-928471"
})

print(result)

invalid_result = get_package_info.invoke({
    "package_name": "invalid/package!"
})

print(invalid_result)
assert "error" in invalid_result, "Expected an invalid-name error."

assert "was not found on PyPI" in result.get("error", "")