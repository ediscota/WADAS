# This file is part of WADAS project.
#
# WADAS is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# WADAS is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with WADAS. If not, see <https://www.gnu.org/licenses/>.
#
# Description: Which models are placed where right now, read from the names of the Ray actors.

"""The models of the pipelines are Ray actors, and Ray knows which of them are alive.

Every model actor gets a name that says what it is and where it runs:

    wadas-model|<role>|<device>|<node id>|<random suffix>

so that a scheduler can see, at any moment and from any process, the models placed on every
node and device. Nothing has to be released: an actor that dies (its pipeline ended, or its
process crashed) disappears from the list by itself, which a record with a time limit cannot do
for pipelines that run for minutes or hours.
"""

import logging
import uuid

logger = logging.getLogger(__name__)

PREFIX = "wadas-model"
SEPARATOR = "|"


def actor_name(role, device, node_id):
    """Name of the actor of a model of `role` ("DETECTION", "CLASSIFICATION") on `device` of
    the node `node_id`. The suffix keeps the names of several pipelines apart."""
    return SEPARATOR.join((PREFIX, role, device, node_id, uuid.uuid4().hex[:8]))


def parse_actor_name(name):
    """{"role", "device", "node_id"} of a name made by `actor_name`, or None for any other."""
    parts = name.split(SEPARATOR)
    if len(parts) != 5 or parts[0] != PREFIX:
        return None
    return {"role": parts[1], "device": parts[2], "node_id": parts[3]}


def active_placements():
    """[(node_id, device, role)] of the models alive now in the whole cluster.

    On any failure it behaves as if there were none, and says so: a broken listing must not
    stop the scheduling."""
    try:
        import ray.util

        # All the namespaces: every pipeline process connects to Ray with a namespace of its own
        entries = ray.util.list_named_actors(all_namespaces=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not list the model actors, ignoring them: %s", exc)
        return []
    placements = []
    for entry in entries:
        name = entry["name"] if isinstance(entry, dict) else entry
        if parsed := parse_actor_name(name):
            placements.append((parsed["node_id"], parsed["device"], parsed["role"]))
    return placements
