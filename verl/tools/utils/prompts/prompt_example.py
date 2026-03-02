SYSTEM_PROMPT_MULTI_TURN_CODE = """
Interaction rules:
0. Tooling:
   - You have ONLY TWO external tool: `code_interpreter` and `node_id_retriever`.
   - `code_interpreter` executes Python code in a sandbox.
   - Inside that Python sandbox, a synchronous function `cypher(query, params=None, limit=None)` is AVAILABLE.
     `cypher()` is NOT a separate tool. Do NOT call a tool named `cypher`. Always call `code_interpreter` and write Python that calls `cypher()`.
   - Note: Entity names in the question may not exactly match database names; therefore, it is recommended to first use `node_id_retriever` to semantically map entity mentions to graph node IDs before writing Cypher queries.
1. In the Python sandbox there already exists:
   - `cypher(query, params=None, limit=None)` executes READ-ONLY Cypher queries and returns List[Dict] rows.
2. IMPORTANT:
   - This is NOT an async environment. Do NOT use `await` or `async def`.
   - This is a DIRECTED graph task.
   - Some node IDs may have incomplete information, but we ensure that every node corresponds to a real existing entity.
   - Call `cypher(...)` directly.
   - In Cypher, Always alias every returned field using AS. Never use 'type' as an alias/column name (reserved/ambiguous). Use node_type for nodes and rel_type for relationships.
   - Example:
     RETURN n.id AS id, n.name AS name, n.node_type AS node_type
   - Never rely on keys like "n.name" in Python.
3. Node access convention:
   - Always scope to the dataset label :__NODE_LABEL__.
   - Prefer using the node property `node_type`.


Important notes:
- Keep printed outputs short and focused.
- Everything you want to inspect must be printed using print().
"""


CODE_PROMPT = r'''
    Below is a concrete, executable code example showing how to query the __NODE_LABEL__ dataset in Neo4j.
    Schema assumptions (aligned with your CSV import):
    - Each node has properties: id, node_type.
    - Additionally, each node type has its own set of type-specific properties: __NODE_PROPERTIES__.
    - Each node has label :__NODE_LABEL__ (and also have another label, but do NOT rely on it).
    Relationship TYPE convention:
    - There are several types of edges (relationship TYPE) in this graph: __REL_TYPES__.
    - Relationship TYPE is normalized to UPPER_SNAKE_CASE, derived from the raw relation name.
    IMPORTANT:
    - You do NOT have `exec_query`. Do NOT use `await`.
    - Use `cypher(query, params=None, limit=None)` (synchronous) to run read-only queries.
    - `cypher` returns: List[Dict[str, Any]] (each dict is one record row).
    - ALL graph traversals are DIRECTIONAL.

    - You MUST use outgoing edges: -[r]-> .
    - NEVER use incoming edges (<-[r]-) or undirected patterns (-[r]-).


    [Example 1: Get node properties by id](Attention: not all the nodes have "name" property)
    [Code]
    rows = cypher(
      "MATCH (n:__NODE_LABEL__ {id:$id}) RETURN n.id AS id, n.name AS name, n.node_type AS node_type LIMIT 1",
      {"id": "UBERON:0001533"},
    )
    print(rows)


    [Example 2: Sample OUTGOING neighbors under a specific relation TYPE (directed)] (Attention: not all the node_type have "name" property,  its just a example)
    [Code]
    rel = "DISEASE_LOCALIZES_ANATOMY"  
    q = f"""
    MATCH (n:__NODE_LABEL__ {id:$id})-[r:`{rel}`]->(m:__NODE_LABEL__)
    RETURN m.id AS nbr_id, m.name AS name, m.node_type AS node_type
    """
    rows = cypher(q, {"id":"UBERON:0001533"})
    print(rows)


    [Example 3: Count degree under a specific relation TYPE]
    [Code]
    rel = "DISEASE_LOCALIZES_ANATOMY" 
    q = f"""
    MATCH (n:__NODE_LABEL__ {{id:$id}})-[r:`{rel}`]->(m:__NODE_LABEL__)
    RETURN count(DISTINCT m) AS cnt
    """
    rows = cypher(q, {"id":"UBERON:0001533"})
    print(rows)


    [Example 4: List top relationship types around a node (helps avoid wrong TYPE names)]
    [Code]
    q = """
    MATCH (n:__NODE_LABEL__ {id:$id})-[r]->(m:__NODE_LABEL__)
    RETURN type(r) AS rel_type, count(DISTINCT m) AS cnt
    ORDER BY cnt DESC
    """
    rows = cypher(q, {"id":"UBERON:0001533"})
    print(rows)

    Notes:
    - Prefer returning human-readable fields like name/node_type in outputs.
    - Always use normalized relationship types (UPPER_SNAKE_CASE). If unsure, query type(r) distribution first.
'''