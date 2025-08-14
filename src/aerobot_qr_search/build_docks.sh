#!/bin/bash

# Function to build documentation
build_docs() {
    local docs_path="${1:-docs}"  # Use provided path or default to "docs"
    
    echo "Building documentation..."
    echo "Looking for docs directory at: $docs_path"
    
    if [ -d "$docs_path" ]; then
        echo "Found docs directory, building..."
        cd "$docs_path"
        make html
        
        if [ $? -eq 0 ]; then
            echo "Documentation built successfully!"
            echo "Open: file://$(pwd)/build/html/index.html"
        else
            echo "Documentation build failed!"
        fi
        
        cd - > /dev/null  # Return to original directory silently
    else
        echo "No docs directory found at '$docs_path', skipping documentation build"
        echo "Usage: build_docs [path_to_docs_directory]"
        return 1
    fi
}

# Build documentation with optional path parameter
# Usage examples:

# cd project_root
# ./src/aerobot_qr_search/build_docks.sh ./src/aerobot_qr_search/docs/

# First is path to build script
# Second is path to docs

build_docs "$1"