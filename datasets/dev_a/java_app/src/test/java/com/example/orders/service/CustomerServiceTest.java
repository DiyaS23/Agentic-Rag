package com.example.orders.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.verify;

import com.example.orders.model.Customer;
import com.example.orders.repository.CustomerRepository;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

@ExtendWith(MockitoExtension.class)
class CustomerServiceTest {

    @Mock
    private CustomerRepository customerRepository;

    @InjectMocks
    private CustomerService customerService;

    @Test
    void register_ShouldTrimNameAndSave() {
        Customer customer = customerService.register(2L, "  Bob Sample ", "bob@example.com");

        assertEquals("Bob Sample", customer.getName());
        verify(customerRepository).save(customer);
    }

    @Test
    void register_BlankName_ShouldThrow() {
        assertThrows(IllegalArgumentException.class,
                () -> customerService.register(3L, "  ", "x@example.com"));
    }
}
