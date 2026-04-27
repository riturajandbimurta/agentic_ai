from mcp.server.fastmcp import FastMCP
mcp=FastMCP("math")

@mcp.tool()
def add(a:int,b:int)->int:
    """_summary_

    add two numbers 
     
    """
    return a+b
    
@mcp.tool()
def multiply(a:int,b:int)->int:
    """_summary_
    multiply two numbers
    
    """
    return a*b
# the transport=stdio agrument tells the server to:
#use standard input/output(stdin and stdout) to recieve and respond to funciton call:

if __name__ == "__main__":
    mcp.run(transport="stdio")