# Copyright (C) 2020-2026 Fraunhofer ITWM and Sebastian Blauth
#
# This file is part of cashocs.
#
# cashocs is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# cashocs is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with cashocs.  If not, see <https://www.gnu.org/licenses/>.

"""Options for PDE solvers."""

import dataclasses


@dataclasses.dataclass
class GeneralSolverOptions:
    use_symmetric_bcs_elimination: bool = True


@dataclasses.dataclass
class StateSolverOptions:
    pass


@dataclasses.dataclass
class AdjointSolverOptions:
    pass


@dataclasses.dataclass
class GradientSolverOptions:
    pass
