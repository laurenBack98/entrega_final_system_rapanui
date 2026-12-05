import asyncio
import httpx

BASE_URL = "http://127.0.0.1:8000"


async def wait_for_completion(client: httpx.AsyncClient, task_id: str, timeout: int = 60) -> dict:
    """Consulta el estado de la tarea periódicamente hasta completarse o requerir aprobación."""
    for _ in range(timeout // 2):
        response = await client.get(f"{BASE_URL}/tasks/{task_id}")
        data = response.json()
        status = data.get("status")
        
        if status in ["COMPLETED", "AWAITING_APPROVAL", "FAILED"]:
            return data
        
        await asyncio.sleep(2)
    return {"status": "TIMEOUT", "error": "Excedió el tiempo límite"}


async def test_rag_query(client: httpx.AsyncClient):
    print("\n🔹 [Test 1] Consulta de Catálogo con RAG (Sin HITL)...")
    payload = {"query": "¿Qué opciones de chocolate amargo tienen en Rapanui?"}
    
    res = await client.post(f"{BASE_URL}/tasks", json=payload)
    assert res.status_code == 202, f"Error al crear tarea: {res.text}"
    task_id = res.json()["task_id"]
    print(f"   -> Tarea creada con ID: {task_id}")
    
    result = await wait_for_completion(client, task_id)
    print(f"   -> Estado final: {result['status']}")
    assert result["status"] == "COMPLETED", "La consulta RAG debió finalizar en COMPLETED"
    assert result.get("result", {}).get("final_message"), "Debe devolver final_message"
    print("   ✅ Test 1 Aprobado: RAG respondió con información del catálogo.")


async def test_hitl_workflow(client: httpx.AsyncClient):
    print("\n🔹 [Test 2] Flujo de Cotización de Volumen con HITL...")
    payload = {"query": "Necesito armar un presupuesto para 30 cajas de Fra-Nui de chocolate con leche"}
    
    res = await client.post(f"{BASE_URL}/tasks", json=payload)
    assert res.status_code == 202, f"Error al crear tarea: {res.text}"
    task_id = res.json()["task_id"]
    print(f"   -> Tarea creada con ID: {task_id}")
    
    # 1. Verificar pausa en AWAITING_APPROVAL
    state = await wait_for_completion(client, task_id)
    print(f"   -> Estado tras análisis: {state['status']}")
    assert state["status"] == "AWAITING_APPROVAL", "Debe pausarse esperando aprobación humana"
    assert state.get("approval_context") is not None, "Debe contener approval_context"
    print("   -> Contexto de aprobación detectado correctamente.")
    
    # 2. Enviar aprobación humana
    print("   -> Enviando decisión humana (/approve)...")
    approve_res = await client.post(
        f"{BASE_URL}/tasks/{task_id}/approve",
        json={"approved": True, "feedback": "Cotización aprobada por supervisor"}
    )
    assert approve_res.status_code == 200, "Error en endpoint /approve"
    
    # 3. Verificar reanudación y finalización
    final_state = await wait_for_completion(client, task_id)
    print(f"   -> Estado tras reanudación: {final_state['status']}")
    assert final_state["status"] == "COMPLETED", "La tarea debió finalizar tras el resume"
    print("   ✅ Test 2 Aprobado: Grafo pausado y reanudado exitosamente vía HITL.")


async def main():
    print("==================================================")
    print("🚀 Iniciando Suite de Evaluación: Rapanui Intelligence")
    print("==================================================")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Check de salud
        health = await client.get(f"{BASE_URL}/health")
        if health.status_code != 200:
            print("❌ La API no está corriendo en http://127.0.0.1:8000. Levantala primero.")
            return
        
        await test_rag_query(client)
        await test_hitl_workflow(client)

    print("\n==================================================")
    print("🎉 Evaluación completada con éxito.")
    print("==================================================")


if __name__ == "__main__":
    asyncio.run(main())
