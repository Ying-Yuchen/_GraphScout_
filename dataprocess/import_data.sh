docker run --rm --name neo4j_import \
  -v /your/path/to/data:/data \
  -v /your/path/to/logs:/logs \
  -v /your/path/to/processed/data:/dataset \
  neo4j:2025.11.2 \
  neo4j-admin database import full neo4j \
    --nodes=/dataset/biomedical/nodes.csv \
    --nodes=/dataset/goodreads/nodes.csv \
    --nodes=/dataset/amazon/nodes.csv \
    --nodes=/dataset/dblp/nodes.csv \
    --nodes=/dataset/maple/biology/nodes.csv \
    --nodes=/dataset/maple/chemistry/nodes.csv \
    --nodes=/dataset/maple/materials_science/nodes.csv \
    --nodes=/dataset/maple/medicine/nodes.csv \
    --nodes=/dataset/maple/physics/nodes.csv \
    --nodes=/dataset/legal/nodes.csv \
    --relationships=/dataset/biomedical/edges.csv \
    --relationships=/dataset/goodreads/edges.csv \
    --relationships=/dataset/amazon/edges.csv \
    --relationships=/dataset/dblp/edges.csv \
    --relationships=/dataset/maple/biology/edges.csv \
    --relationships=/dataset/maple/chemistry/edges.csv \
    --relationships=/dataset/maple/materials_science/edges.csv \
    --relationships=/dataset/maple/medicine/edges.csv \
    --relationships=/dataset/maple/physics/edges.csv \
    --relationships=/dataset/legal/edges.csv \
    --overwrite-destination=true \
    --verbose
