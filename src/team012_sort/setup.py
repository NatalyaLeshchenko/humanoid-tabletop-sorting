from setuptools import setup

package_name = "team012_sort"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="team012",
    maintainer_email="team012@example.com",
    description="Team 012 sort2/sort3 solution (pipeline runs from run.sh).",
    license="Apache-2.0",
)
