# Changelog

## v1.43.4 (2026-12-23)

### Bug Fixes and Other Changes

 * reject duplicate OpenQASM gate definitions

## v1.43.3 (2026-12-22)

### Bug Fixes and Other Changes

 * Add reset to supported operations
 * Formatting

## v1.43.2 (2026-11-23)

### Bug Fixes and Other Changes

 * apply noise pragmas after mid-circuit measurement branching

## v1.43.1.post0 (2026-11-19)

### Documentation Changes

 * Python 3.14 and 3.15

## v1.43.1 (2026-11-03)

### Bug Fixes and Other Changes

 * Raise error on `Sum` observables

## v1.43.0 (2026-10-29)

### Features

 * Shared index resolution in `AbstractProgramContext`

## v1.42.1 (2026-10-28)

### Bug Fixes and Other Changes

 * apply pow modifier to cnot and swap gates

## v1.42.0 (2026-10-27)

### Features

 * Report OpenQASM output variables in simulation results

### Bug Fixes and Other Changes

 * support register measurement and loop-scoped registers

## v1.41.2 (2026-10-26)

### Bug Fixes and Other Changes

 * support measurement in classical declaration initializer

## v1.41.1 (2026-10-19)

### Bug Fixes and Other Changes

 * Record measurements into named classical registers

## v1.41.0 (2026-10-12)

### Features

 * Add classical register model and register table

## v1.40.2 (2026-09-17)

### Bug Fixes and Other Changes

 * resolve measurement destination index before branching

## v1.40.1.post0 (2026-09-02)

### Documentation Changes

 * add llms.txt generation

## v1.40.1 (2026-08-20)

### Bug Fixes and Other Changes

 * route pragma HardwareQubit references through qubit_table

## v1.40.0 (2026-08-14)

### Features

 * Output variable interface in `AbstractProgramContext`

## v1.39.9 (2026-08-06)

### Bug Fixes and Other Changes

 * broadcast bare-register operand in standard-observable result-type pragma

## v1.39.8 (2026-07-31)

### Bug Fixes and Other Changes

 * reduce max loop iterations from 100k to 1k
 * cap static while-loop unrolling to prevent infinite loops

## v1.39.7 (2026-07-30)

### Bug Fixes and Other Changes

 * inner-scope shadowing during branched identifier lookup
 * remove setuptools pin and pkg_resources usage

## v1.39.6 (2026-07-20)

### Bug Fixes and Other Changes

 * Report per-measurement history for repeated MCMs on same qubit

## v1.39.5 (2026-06-22)

### Bug Fixes and Other Changes

 * Add timestamps to task metadata

## v1.39.4 (2026-06-04)

### Bug Fixes and Other Changes

 * Correct qubit count for MCM with noncontiguous qubits
 * Handle Projection and Reset in DensityMatrixSimulation

## v1.39.3 (2026-05-15)

### Bug Fixes and Other Changes

 * fix(interpreter): Skip rvalue evaluation for MCM-dependent assignments in non-simulating contexts

## v1.39.2 (2026-05-11)

### Bug Fixes and Other Changes

 * Rename `Measure` to `Projection`

## v1.39.1 (2026-05-04)

### Bug Fixes and Other Changes

 * shallow-copy circuit instructions into initial branched path
 * Delegate branch calculation to correct simulator

## v1.39.0 (2026-04-29)

### Features

 * Support IQM classical control gates

### Bug Fixes and Other Changes

 * Implementation-independent MCM check
 * Proper handling of classical assignments and pure classical control

## v1.38.1 (2026-04-22)

### Bug Fixes and Other Changes

 * strip verbatim box in DensityMatrixSimulator to allow noise pragmas

## v1.38.0 (2026-04-21)

### Features

 * add handle_loop_continue hook for program contexts

## v1.37.3 (2026-04-20)

### Bug Fixes and Other Changes

 * add a circuit validation test and github action

## v1.37.2 (2026-04-16)

### Bug Fixes and Other Changes

 * Pre-evaluate complex branching conditions in interpreter

## v1.37.1 (2026-04-15)

### Bug Fixes and Other Changes

 * Simplify MCM handling in context

## v1.37.0 (2026-04-14)

### Features

 * Classical control flow with mid circuit measurements

## v1.36.1 (2026-04-13)

### Bug Fixes and Other Changes

 * Correct CNot logic in for larger qubits

## v1.36.0 (2026-04-09)

### Features

 * add MCM delegation pattern

## v1.35.0 (2026-04-08)

### Features

 * interpreter improvements, measure and reset

## v1.34.1 (2026-02-23)

### Bug Fixes and Other Changes

 * Fix build failures

## v1.34.0 (2026-01-30)

### Deprecations and Removals

 * Drop Python 3.10

## v1.33.0 (2026-01-19)

### Features

 * add visitor for barrier in interpreter

## v1.32.2 (2026-01-15)

### Bug Fixes and Other Changes

 * support physical qubit syntax in result pragmas

## v1.32.1 (2025-12-22)

### Bug Fixes and Other Changes

 * Make advanced OpenQASM warning optional

## v1.32.0 (2025-10-16)

### Deprecations and Removals

 * Ensure schema compatibility

## v1.31.8 (2025-10-15)

### Bug Fixes and Other Changes

 * Extract `controlled_matrix` function

## v1.31.7 (2025-10-14)

### Bug Fixes and Other Changes

 * add program set action type to device properties
 * Expand controlled matrices for DM right multiplication

## v1.31.6 (2025-10-13)

### Bug Fixes and Other Changes

 * Bump version number manually

## v1.31.4 (2025-10-07)

### Bug Fixes and Other Changes

 * only apply basis instructions when needed

## v1.31.3 (2025-10-06)

### Bug Fixes and Other Changes

 * remove some specialized gate multiplications

## v1.31.2 (2025-09-23)

### Bug Fixes and Other Changes

 * Support control modifiers in `braket_dm`

## v1.31.1 (2025-09-20)

### Bug Fixes and Other Changes

 * Remove superoperator gate application
 * add gate_applications back to the dm sim

## v1.31.0 (2025-09-19)

### Features

 * generalize diagonal gate dispatch
 * Optimize performance with ping-pong buffers and optimized gate application

### Bug Fixes and Other Changes

 * add gate_types for dispatch and use np.kron for dm gate_ops
 * correctly pull formatted results
 * formatting results
 * change retrieve_samples for the dm simulator

## v1.30.1 (2025-09-10)

### Bug Fixes and Other Changes

 * Python 3.10 syntax

## v1.30.0 (2025-09-08)

### Features

 * add tests to make sure that the simulators can handle barrier instructions

## v1.29.0 (2025-08-21)

### Deprecations and Removals

 * Drop Python 3.9, support 3.12, 3.13

### Bug Fixes and Other Changes

 * Pass username to testenv
 * Formatting

### Documentation Changes

 * Add Python 3.12, 3.13 to supported versions

## v1.28.0 (2025-08-18)

### Features

 * Support verbatim boxes in interpreter

### Bug Fixes and Other Changes

 * bump antlr to 4.13.2

## v1.27.0 (2025-08-13)

### Features

 * Program sets

## v1.26.7 (2025-06-19)

### Bug Fixes and Other Changes

 * Input type in _apply_hamiltonian

## v1.26.6 (2025-06-18)

### Bug Fixes and Other Changes

 * change numpy tostring to tobytes

## v1.26.5 (2025-05-21)

### Bug Fixes and Other Changes

 * typo detuing to detuning

## v1.26.4 (2025-02-08)

### Bug Fixes and Other Changes

 * update pytest version to fix security vuln
 * Failing linting CI test

## v1.26.3 (2025-01-28)

### Bug Fixes and Other Changes

 * Feature/rydberg longer evolution time

## v1.26.2 (2024-12-06)

### Bug Fixes and Other Changes

 * remove redundant reshape

## v1.26.1 (2024-11-25)

### Bug Fixes and Other Changes

 * update numpy random function to use a generator

## v1.26.0 (2024-06-27)

### Features

 * Introduce `run_multiple` method

### Bug Fixes and Other Changes

 * Ignore `qubit_count` parameter for JAQCD

## v1.25.0 (2024-06-26)

### Features

 * Track classical register indices for measurements

### Bug Fixes and Other Changes

 * Include measured in noncontiguous qubit map

## v1.24.1 (2024-06-26)

### Bug Fixes and Other Changes

 * Use csr_matrix.getH() instead of H

## v1.24.0 (2024-06-24)

### Features

 * support non-contiguous qubit indices local simulator

## v1.23.4 (2024-06-20)

### Bug Fixes and Other Changes

 * use numpy for float comparison

## v1.23.3 (2024-06-19)

### Bug Fixes and Other Changes

 * fix signed integer casting

## v1.23.2 (2024-05-02)

### Bug Fixes and Other Changes

 * Integer division for `IntegerLiteral`s

## v1.23.1 (2024-04-29)

### Bug Fixes and Other Changes

 * Optional ctrl for `U`, add tests

## v1.23.0 (2024-04-22)

### Features

 * add phaserx gate

## v1.22.0 (2024-04-16)

### Features

 * local detuning validation for ahs

## v1.21.6 (2024-04-15)

### Bug Fixes and Other Changes

 * Gates inherit `targets`
 * Make `GPhase` more efficient
 * rename shifting field to local detuning

## v1.21.5 (2024-04-11)

### Bug Fixes and Other Changes

 * Fix a bug in the AHS local simulator when using local detuning with certain pattern with empty sites

## v1.21.4 (2024-04-10)

### Bug Fixes and Other Changes

 * support measurements on qubits without gates

## v1.21.3 (2024-04-08)

### Bug Fixes and Other Changes

 * make shifting fields backwards compatible with change to localDe…

## v1.21.2 (2024-03-28)

### Bug Fixes and Other Changes

 * support pydantic 2.x

## v1.21.1 (2024-03-27)

### Bug Fixes and Other Changes

 * constrain the schemas for upgrading Pydantic

## v1.21.0 (2024-03-19)

### Features

 * allow support for a subset of measurements

## v1.20.6 (2024-03-11)

### Bug Fixes and Other Changes

 * typing issue for apply_hamiltonian

## v1.20.5 (2024-03-05)

### Bug Fixes and Other Changes

 * update schema version to latest in setup.py

## v1.20.4 (2024-03-04)

### Bug Fixes and Other Changes

 * make the dimension a PositiveInt for typing

## v1.20.3 (2024-03-04)

### Bug Fixes and Other Changes

 * add in setuptools for publishing to pypi

## v1.20.2 (2024-03-02)

### Bug Fixes and Other Changes

 * add tox read only linters

## v1.20.1 (2023-10-11)

### Bug Fixes and Other Changes

 * Use builtins for type hints

## v1.20.0.post0 (2023-09-14)

### Documentation Changes

 * Replace aws org with amazon-braket
 * change the sphinx requirement to be greater than 7.0.0

## v1.20.0 (2023-08-07)

### Features

 * Create OpenQASMSimulator class
 * symbolic built-in functions and constants

### Documentation Changes

 * License header in all code files

## v1.19.1 (2023-08-03)

### Bug Fixes and Other Changes

 * Support `angle` declarations

## v1.19.0.post0 (2023-07-28)

### Documentation Changes

 * update type annotation for handle_parameter_value

## v1.19.0 (2023-07-25)

### Features

 * Support symbolic expressions

## v1.18.3 (2023-07-24)

### Bug Fixes and Other Changes

 * indentation
 * Support for unbounded parametric circuits

## v1.18.2 (2023-07-11)

### Bug Fixes and Other Changes

 * Update schema dependency to 1.18.0
 * fix index time clamping bug

## v1.18.1 (2023-07-10)

### Bug Fixes and Other Changes

 * Use op names for noise parsing

## v1.18.0 (2023-07-10)

### Features

 * physical qubits
 * Allow prebuilt circuits in `ProgramContext`

### Bug Fixes and Other Changes

 * Include `circuit` property in abstract context
 * progress bar of ahs simulator

## v1.17.0 (2023-07-06)

### Features

 * `AbstractProgramContext` interface

### Bug Fixes and Other Changes

 * flip internal mapping for ctrl/negctrl
 * clamp indexing in scipy integration method

## v1.16.0 (2023-06-29)

### Features

 * add support for python 3.11

## v1.15.0 (2023-06-12)

### Features

 * add optional third angle to MS gate

## v1.14.0.post0 (2023-05-25)

### Documentation Changes

 * add a linter to check proper rst formatting and fix up incorrect docs

## v1.14.0 (2023-05-15)

### Features

 * update local sim properties to include supported modifiers

## v1.13.3 (2023-05-10)

### Bug Fixes and Other Changes

 * New implementation for helper `_get_rabi_dict` in rydberg AHS.

## v1.13.2 (2023-05-01)

### Bug Fixes and Other Changes

 * Modification to `scipy_integrate_ode_run` In braket_ahs local simulator

## v1.13.1 (2023-04-26)

### Bug Fixes and Other Changes

 * test: parallelize test execution for pytest

## v1.13.0 (2023-04-20)

### Features

 * optimize performance for simulating control modifiers

## v1.12.3 (2023-03-29)

### Bug Fixes and Other Changes

 * Revert threshold to switch AHS solvers

### Testing and Release Infrastructure

 * add dependabot updates for GH actions

## v1.12.2 (2023-03-27)

### Bug Fixes and Other Changes

 * update default step value in doc string for the rydberg simulator

## v1.12.1 (2023-03-14)

### Bug Fixes and Other Changes

 * ahs local simulator update

## v1.12.0 (2023-03-03)

### Deprecations and Removals

 * deprecate python 3.7

### Bug Fixes and Other Changes

 * Use `singledispatchmethod` from functools

### Documentation Changes

 * Remove Black badge

## v1.11.5.post0 (2023-02-13)

### Testing and Release Infrastructure

 * update github workflows for node12 retirement

## v1.11.5 (2023-02-09)

### Bug Fixes and Other Changes

 * update: adding build for python 3.10

## v1.11.4 (2023-01-16)

### Bug Fixes and Other Changes

 * tweak noise on sv test

## v1.11.3 (2023-01-05)

### Bug Fixes and Other Changes

 * numpy ragged array error

## v1.11.2 (2023-01-04)

### Bug Fixes and Other Changes

 * remove oq3 named sims

## v1.11.1 (2022-12-13)

### Bug Fixes and Other Changes

 * remove warning for binary expressions

## v1.11.0 (2022-12-07)

### Features

 * Adjoint Gradient changes

### Bug Fixes and Other Changes

 * Relax pydantic version constraint

## v1.10.2 (2022-11-22)

### Bug Fixes and Other Changes

 * regex escape char in unit test

## v1.10.1.post0 (2022-11-21)

### Testing and Release Infrastructure

 * Remove Ocean plugin from dependent tests

## v1.10.1 (2022-11-15)

### Bug Fixes and Other Changes

 * Reference code from the current commit for dependent tests

## v1.10.0 (2022-10-31)

### Features

 * neutral atom simulator

## v1.9.1 (2022-10-27)

### Bug Fixes and Other Changes

 * Allow verbatim pragma

## v1.9.0 (2022-09-15)

### Features

 * update antlr version to 4.9.2

## v1.8.1 (2022-08-31)

### Bug Fixes and Other Changes

 * add native gates to device properties

## v1.8.0 (2022-08-29)

### Features

 * add ionq native gates
 * optimize interpretation by enabling direct computation of bu…

## v1.7.2.post0 (2022-08-10)

### Testing and Release Infrastructure

 * Don't run tests on push to feature branches
 * Add SF plugin to dependent tests

## v1.7.2 (2022-08-05)

### Bug Fixes and Other Changes

 * correct behavior for result types all

## v1.7.1 (2022-08-04)

### Bug Fixes and Other Changes

 * rebuild parsers with new antlr version

## v1.7.0 (2022-08-04)

### Features

 * Simulation of OpenQASM programs

## v1.6.3 (2022-08-04)

### Bug Fixes and Other Changes

 * remove pytester
 * bump pytest version further
 * modify pytester reference to _pytest.pytester
 * pin pytest version for pytester plugin
 * Enable simulation of OpenQASM programs 🚀 (#💯)

## v1.6.2 (2022-04-19)

### Bug Fixes and Other Changes

 * align ECR gate definition with OQC

## v1.6.1 (2022-04-15)

### Bug Fixes and Other Changes

 * ensure correct behavior for target ordering with DensityMatrix r…

## v1.6.0 (2022-04-12)

### Features

 * add ECR gate (#5)

## v1.5.0 (2022-02-01)

### Features

 * adding two qubit Pauli channels

## v1.4.0 (2022-01-27)

### Features

 * added controlled-sqrt-not gate.

### Bug Fixes and Other Changes

 * Add controlled-sqrt-not gate to dm simulator

## v1.3.0 (2021-08-23)

### Features

 * Calculate arbitrary observables

## v1.2.3 (2021-08-12)

### Bug Fixes and Other Changes

 * Calculate exact statistics from trace

### Documentation Changes

 * Doc corrections

## v1.2.2 (2021-08-06)

### Bug Fixes and Other Changes

 * Reconcile supported operations with managed format

## v1.2.1 (2021-05-26)

### Bug Fixes and Other Changes

 * Fix perf tests

## v1.2.0 (2021-05-24)

### Features

 * Density matrix simulator

### Testing and Release Infrastructure

 * Use GitHub source for tox tests

## v1.1.1.post2 (2021-03-19)

### Testing and Release Infrastructure

 * Run unit tests for dependent packages

## v1.1.1.post1 (2021-03-11)

### Testing and Release Infrastructure

 * Add Python 3.9

## v1.1.1.post0 (2021-03-03)

### Testing and Release Infrastructure

 * Add team to CODEOWNERS
 * Use main instead of PyPi for build dependencies

## v1.1.1 (2021-01-27)

### Bug Fixes and Other Changes

 * Make tensor products more efficient

## v1.1.0.post2 (2021-01-12)

### Testing and Release Infrastructure

 * Enable Codecov

## v1.1.0.post1 (2020-12-30)

### Testing and Release Infrastructure

 * Add build badge
 * Use GitHub Actions for CI

## v1.1.0.post0 (2020-12-04)

### Testing and Release Infrastructure

 * Change tox basepython to python3

## v1.1.0 (2020-11-26)

### Features

 * Always accept identity observable factors

## v1.0.1.post0 (2020-10-30)

### Testing and Release Infrastructure

 * updating CODEOWNERS

## v1.0.1 (2020-10-29)

### Bug Fixes and Other Changes

 * Enable simultaneous measurement of observables with shared factors

## v1.0.0.post2 (2020-09-09)

### Documentation Changes

 * Add README badges
 * Get Read the Docs working
 * add readthedocs link

### Testing and Release Infrastructure

 * Add CHANGELOG.md
 * Update formatting to follow new black rules
 * Automatically publish to PyPi
 * add stale workflow and labels to issues templates

## v1.0.0.post1 (2020-08-14)

The only way to update a description in PyPi is to upload new files;
however, uploading an existing version is prohibited. The recommended
way to deal with this is with
[post-releases](https://www.python.org/dev/peps/pep-0440/#post-releases).

## v1.0.0 (2020-08-13)

This is the public release of the Amazon Braket Default Simulator!

The Amazon Braket Default Simulator is a Python open source library that provides an implementation of a quantum simulator that you can run locally.
